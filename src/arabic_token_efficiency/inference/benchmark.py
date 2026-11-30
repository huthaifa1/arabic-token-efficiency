"""Measured local inference cost for meaning-equivalent prompts.

For each prompt the benchmark times, with CUDA synchronisation:
  prefill  one forward pass over the whole prompt (builds the KV cache)
  decode   a fixed number of greedy steps reusing the cache

The decode length is forced to be identical for every prompt so that prefill
differences caused by the input representation are not confounded with
different output lengths. Output-side token cost is a separate question.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import InferenceConfig, config_hash
from ..datasets import load_corpus
from ..evaluation.stats import paired_ratio_ci, stream
from ..normalization import Pipeline
from ..utils import (
    git_revision,
    hardware_info,
    package_versions,
    repo_root,
    set_seed,
    utc_now,
    write_json,
)
from .energy import PowerSampler


def build_prompts(
    corpus: pd.DataFrame, cfg: InferenceConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Concatenate consecutive parallel sentences into prompts aligned across varieties.

    Blocks are drawn at random (seeded) from the whole split, not taken from its start, so a
    small run is not confined to one domain.
    """
    df = corpus[corpus["variety"].isin(cfg.varieties) & corpus["parallel_id"].notna()]
    wide = df.pivot(index="parallel_id", columns="variety", values="text").dropna()
    wide = wide.loc[
        sorted(wide.index, key=lambda pid: (pid.rsplit(":", 1)[0], int(pid.rsplit(":", 1)[1])))
    ]
    k = cfg.sentences_per_prompt
    n_blocks = len(wide) // k
    chosen = sorted(rng.permutation(n_blocks)[: cfg.max_prompts].tolist())
    cluster_of = df.groupby("parallel_id")["cluster"].first()
    normalize = (
        Pipeline(cfg.normalization_profile.transforms) if cfg.normalization_profile else None
    )
    rows = []
    for p in chosen:
        block = wide.iloc[p * k : (p + 1) * k]
        for variety in cfg.varieties:
            text = " ".join(block[variety])
            rows.append(
                {
                    "prompt_id": p,
                    "cluster": cluster_of.loc[block.index[0]] if k == 1 else f"block:{p}",
                    "variety": variety,
                    "text": normalize(text) if normalize else text,
                }
            )
    return pd.DataFrame(rows)


def _sync(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_prompt(model, input_ids, decode_tokens: int, torch) -> dict:
    with torch.inference_mode():
        _sync(torch)
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        _sync(torch)
        t1 = time.perf_counter()
        past = out.past_key_values
        for _ in range(decode_tokens):
            out = model(input_ids=next_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        _sync(torch)
        t2 = time.perf_counter()
    return {"prefill_s": t1 - t0, "decode_s": t2 - t1}


def run(cfg: InferenceConfig, root: Path | None = None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = root or repo_root()
    code = git_revision()
    rng = set_seed(cfg.seed)
    corpus = load_corpus(root / cfg.corpus_manifest, root)
    prompts = build_prompts(corpus[corpus["split"] == cfg.split], cfg, rng)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model.source, revision=cfg.model.revision)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.source, revision=cfg.model.revision, dtype=getattr(torch, cfg.model.dtype)
    ).to(device)
    model.eval()

    encoded = [tok(t, return_tensors="pt").input_ids.to(device) for t in prompts["text"]]
    prompts["n_prompt_tokens"] = [e.shape[1] for e in encoded]
    prompts["n_chars"] = prompts["text"].str.len()

    for i in range(min(5, len(encoded))):
        time_prompt(model, encoded[i], cfg.decode_tokens, torch)

    timings: dict[int, list[dict]] = {i: [] for i in range(len(encoded))}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()
    with PowerSampler() as power:
        for _ in range(cfg.repeats):
            for i in rng.permutation(len(encoded)):
                timings[int(i)].append(
                    time_prompt(model, encoded[int(i)], cfg.decode_tokens, torch)
                )
    wall_seconds = time.perf_counter() - wall_start

    for key in ("prefill_s", "decode_s"):
        prompts[key] = [float(np.median([t[key] for t in timings[i]])) for i in range(len(encoded))]
    prompts["end_to_end_s"] = prompts["prefill_s"] + prompts["decode_s"]
    prompts["decode_tokens"] = cfg.decode_tokens
    prompts["decode_tokens_per_s"] = cfg.decode_tokens / prompts["decode_s"]
    prompts["prefill_tokens_per_s"] = prompts["n_prompt_tokens"] / prompts["prefill_s"]

    b = cfg.bootstrap
    wide = prompts.pivot(index="prompt_id", columns="variety")
    clusters = prompts.groupby("prompt_id")["cluster"].first().loc[wide.index].to_numpy()
    rows = []
    for variety in cfg.varieties:
        row = {"variety": variety, "n_prompts": len(wide)}
        for metric in ("n_prompt_tokens", "prefill_s", "decode_s", "end_to_end_s"):
            row[f"{metric}_mean"] = float(wide[metric][variety].mean())
            if variety != cfg.reference_variety:
                ci = paired_ratio_ci(
                    wide[metric][variety].to_numpy(),
                    wide[metric][cfg.reference_variety].to_numpy(),
                    stream(cfg.seed, "inference", metric, variety),
                    b.n_resamples,
                    b.confidence,
                    clusters=clusters,
                )
                row[f"{metric}_ratio"] = ci.estimate
                row[f"{metric}_ratio_low"] = ci.low
                row[f"{metric}_ratio_high"] = ci.high
        rows.append(row)
    summary = pd.DataFrame(rows)

    workload = {
        "wall_seconds": wall_seconds,
        "gpu_hours": wall_seconds / 3600 if device == "cuda" else 0.0,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "energy_joules": power.joules,
        "mean_power_watts": power.mean_watts,
        "energy_note": "whole-board NVML power over the timed loop; includes idle draw",
        "prompt_passes": cfg.repeats * len(encoded),
    }

    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    prompts.drop(columns=["text"]).to_csv(out / "per_prompt.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    write_json(
        out / "run.json",
        {
            "experiment": cfg.experiment,
            "kind": cfg.kind,
            "hypothesis": cfg.hypothesis,
            "baseline": cfg.baseline,
            "created_utc": utc_now(),
            "config_hash": config_hash(cfg),
            "config": cfg.model_dump(mode="json"),
            "code": code,
            "hardware": hardware_info(),
            "packages": package_versions(("torch", "transformers", "tokenizers")),
            "workload": workload,
            "artifacts": ["per_prompt.csv", "summary.csv", "run.json"],
        },
    )
    return {"output_dir": str(out), "summary": summary, "workload": workload, "per_prompt": prompts}
