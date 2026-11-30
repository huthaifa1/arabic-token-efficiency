"""Tokenizer benchmark: per-sample counts, aggregates, paired parity and latency."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BenchmarkConfig, config_hash
from ..datasets import load_corpus
from ..tokenizers import LoadedTokenizer, load
from ..utils import (
    git_revision,
    hardware_info,
    package_versions,
    repo_root,
    set_seed,
    utc_now,
    write_json,
)
from .metrics import aggregate, text_lengths
from .stats import paired_ratio_ci, stream

META = [
    "sample_id",
    "variety",
    "script",
    "source",
    "register",
    "split",
    "parallel_id",
    "validated",
    "cluster",
]


def count_tokens(corpus: pd.DataFrame, tokenizer: LoadedTokenizer) -> pd.DataFrame:
    counts = [tokenizer.count_with_unk(t) for t in corpus["text"]]
    out = corpus[META].copy()
    out["tokenizer"] = tokenizer.spec.name
    out["n_tokens"] = [c[0] for c in counts]
    out["n_unk"] = [c[1] for c in counts]
    return pd.concat([out, text_lengths(corpus["text"])], axis=1)


def measure_latency(texts: list[str], tokenizer: LoadedTokenizer, repeats: int) -> dict:
    """Single-threaded, one text per call, median of `repeats` full passes after a warm-up."""
    tokenizer.count_many(texts[:50])
    durations = []
    n_tokens = 0
    for _ in range(repeats):
        start = time.perf_counter()
        n_tokens = sum(tokenizer.count_many(texts))
        durations.append(time.perf_counter() - start)
    seconds = float(np.median(durations))
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {
        "tokenizer": tokenizer.spec.name,
        "n_texts": len(texts),
        "median_seconds": seconds,
        "min_seconds": float(min(durations)),
        "max_seconds": float(max(durations)),
        "us_per_text": 1e6 * seconds / len(texts),
        "us_per_token": 1e6 * seconds / n_tokens,
        "mb_per_second": n_bytes / 1e6 / seconds,
    }


def parity_table(
    per_sample: pd.DataFrame,
    reference_variety: str,
    seed: int,
    n_resamples: int,
    confidence: float,
) -> pd.DataFrame:
    """Token-count ratio of each variety to a reference variety over parallel groups.

    Intervals resample clusters (source article, exam subject), not single items.
    """
    paired = per_sample[per_sample["parallel_id"].notna()]
    cluster_of = paired.groupby("parallel_id")["cluster"].first()
    rows = []
    for tok_name, df in paired.groupby("tokenizer", sort=True):
        wide = df.pivot(index="parallel_id", columns="variety", values="n_tokens")
        if reference_variety not in wide.columns:
            continue
        for variety in wide.columns:
            if variety == reference_variety:
                continue
            both = wide[[variety, reference_variety]].dropna()
            if both.empty:
                continue
            ci = paired_ratio_ci(
                both[variety].to_numpy(),
                both[reference_variety].to_numpy(),
                stream(seed, "parity", tok_name, variety, reference_variety),
                n_resamples,
                confidence,
                clusters=cluster_of.loc[both.index].to_numpy(),
            )
            rows.append(
                {
                    "tokenizer": tok_name,
                    "variety": variety,
                    "reference": reference_variety,
                    "n_pairs": ci.n,
                    "n_clusters": ci.n_clusters,
                    "token_ratio": ci.estimate,
                    "ci_low": ci.low,
                    "ci_high": ci.high,
                }
            )
    return pd.DataFrame(rows)


def run(cfg: BenchmarkConfig, root: Path | None = None) -> dict:
    root = root or repo_root()
    code = git_revision()
    set_seed(cfg.seed)
    corpus = load_corpus(root / cfg.corpus_manifest, root)
    corpus = corpus[corpus["split"] == cfg.split].reset_index(drop=True)
    if corpus.empty:
        raise ValueError(f"no samples in split '{cfg.split}'")

    per_sample_frames, latency_rows, tokenizer_meta = [], [], []
    texts = list(corpus["text"])
    for spec in cfg.tokenizers:
        tok = load(spec)
        per_sample_frames.append(count_tokens(corpus, tok))
        latency_rows.append(measure_latency(texts, tok, cfg.latency_repeats))
        tokenizer_meta.append(
            spec.model_dump() | {"vocab_size": tok.vocab_size, "algorithm": tok.algorithm}
        )
    per_sample = pd.concat(per_sample_frames, ignore_index=True)

    summary = aggregate(per_sample, ["tokenizer", "variety", "source"])
    unk = per_sample.groupby(["tokenizer", "variety", "source"])[["n_unk", "n_tokens"]].sum()
    summary["unk_rate"] = (unk["n_unk"] / unk["n_tokens"]).to_numpy()

    b = cfg.bootstrap
    parity = parity_table(per_sample, cfg.reference_variety, cfg.seed, b.n_resamples, b.confidence)
    parity_msa = parity_table(per_sample, "msa", cfg.seed, b.n_resamples, b.confidence)

    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    per_sample.to_parquet(out / "per_sample.parquet", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    parity.to_csv(out / f"parity_vs_{cfg.reference_variety}.csv", index=False)
    parity_msa.to_csv(out / "parity_vs_msa.csv", index=False)
    pd.DataFrame(latency_rows).to_csv(out / "latency.csv", index=False)
    pd.DataFrame(tokenizer_meta).to_csv(out / "tokenizers.csv", index=False)

    run_record = {
        "experiment": cfg.experiment,
        "kind": cfg.kind,
        "hypothesis": cfg.hypothesis,
        "baseline": cfg.baseline,
        "created_utc": utc_now(),
        "config_hash": config_hash(cfg),
        "config": cfg.model_dump(mode="json"),
        "code": code,
        "hardware": hardware_info(),
        "packages": package_versions(("tokenizers", "transformers", "tiktoken", "sentencepiece")),
        "n_samples": len(corpus),
        "artifacts": sorted(p.name for p in out.iterdir()),
    }
    write_json(out / "run.json", run_record)
    return {"output_dir": str(out), "summary": summary, "parity": parity, "parity_msa": parity_msa}
