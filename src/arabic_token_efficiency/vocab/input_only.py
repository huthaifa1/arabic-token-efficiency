"""Input-only vocabulary extension with self-distilled embeddings (pilot).

Idea under test. Merged "super-tokens" are used only when *reading* a prompt.
The model, its output vocabulary and its softmax are untouched; it still
generates base tokens. Each super-token z = merge(a, b, ...) gets one new input
embedding. The only trained parameters are those embedding rows.

Training signal (no labels): for a text x, the frozen model reading the base
tokens is the teacher, the same frozen model reading the compressed sequence is
the student. At every student position j that ends at base position t(j), the
student's next-token distribution is pulled towards the teacher's at t(j):

    L = mean_j KL( p(. | x_1..t(j)) || p(. | z_1..j) )

Evaluation (paired, dev only): negative log-likelihood of base-token targets
given a prompt that is either raw or compressed. Conditions:

    raw        prompt in base tokens (reference)
    mean_init  super-token embedding = mean of constituent embeddings, no training
    distilled  embeddings after the self-distillation above
    permuted   distilled embeddings assigned to the wrong super-tokens (sensitivity control)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from ..config import BootstrapConfig, ModelSpec, StrictModel, config_hash, load_yaml
from ..datasets import load_corpus
from ..evaluation.stats import paired_mean_diff_ci, paired_ratio_ci, stream
from ..utils import (
    git_revision,
    hardware_info,
    package_versions,
    repo_root,
    set_seed,
    utc_now,
    write_json,
)
from . import bpe


class InputOnlyConfig(StrictModel):
    experiment: str
    kind: Literal["exploratory", "confirmatory"]
    hypothesis: str
    baseline: str
    go_no_go: str
    seed: int = 20261129
    model: ModelSpec
    merges_artifact: str
    budget: int
    fit_manifest: str
    fit_parts: dict[str, int]
    eval_manifest: str
    split: Literal["dev", "heldout"]
    eval_varieties: list[str]
    max_eval_items: int = 400
    train_steps: int = 600
    batch_size: int = 16
    max_base_tokens: int = 96
    learning_rate: float = 1e-3
    prefix_fraction: float = Field(default=0.6, gt=0.1, lt=0.9)
    bootstrap: BootstrapConfig = BootstrapConfig()
    output_dir: str

    @model_validator(mode="after")
    def _exploratory_uses_dev(self) -> InputOnlyConfig:
        if self.kind == "exploratory" and self.split == "heldout":
            raise ValueError("exploratory experiments must not read the held-out split")
        return self


def load_config(path: str | Path) -> InputOnlyConfig:
    return InputOnlyConfig.model_validate(load_yaml(path))


def compress(table: bpe.MergeTable, ids: list[int], budget: int) -> tuple[list[int], list[int]]:
    """Compressed ids and, for each, the index of the last base token it covers."""
    out = table.apply(ids, budget)
    ends, pos = [], -1
    for x in out:
        pos += len(table.constituents(x)) if x >= table.first_new_id else 1
        ends.append(pos)
    return out, ends


class Embedder:
    """Looks up base embeddings for base ids and trainable rows for super-tokens."""

    def __init__(self, model, table: bpe.MergeTable, budget: int, torch):
        self.torch = torch
        self.base = model.get_input_embeddings().weight
        self.first = table.first_new_id
        with torch.no_grad():
            rows = [
                self.base[torch.tensor(table.constituents(self.first + r), device=self.base.device)]
                .float()
                .mean(0)
                for r in range(budget)
            ]
        self.mean_init = torch.stack(rows)
        self.new = torch.nn.Parameter(self.mean_init.clone())

    def __call__(self, ids: list[int], rows=None):
        torch = self.torch
        rows = self.new if rows is None else rows
        t = torch.tensor(ids, device=self.base.device)
        is_new = t >= self.first
        base_part = self.base[torch.where(is_new, torch.zeros_like(t), t)].float()
        new_part = rows[torch.where(is_new, t - self.first, torch.zeros_like(t))]
        return torch.where(is_new.unsqueeze(-1), new_part, base_part)


def _pad(embs, torch):
    lengths = [e.shape[0] for e in embs]
    width = max(lengths)
    batch = torch.zeros(len(embs), width, embs[0].shape[1], device=embs[0].device)
    mask = torch.zeros(len(embs), width, dtype=torch.long, device=embs[0].device)
    for i, e in enumerate(embs):
        batch[i, : e.shape[0]] = e
        mask[i, : e.shape[0]] = 1
    return batch, mask


def distill(
    model, tok, embedder, table, cfg: InputOnlyConfig, lines: list[str], rng, torch
) -> list:
    opt = torch.optim.Adam([embedder.new], lr=cfg.learning_rate)
    dtype = next(model.parameters()).dtype
    history = []
    order = rng.permutation(len(lines))
    cursor = 0
    for step in range(cfg.train_steps):
        batch_ids = []
        while len(batch_ids) < cfg.batch_size:
            ids = tok(lines[int(order[cursor % len(order)])], add_special_tokens=False).input_ids
            cursor += 1
            ids = ids[: cfg.max_base_tokens]
            if len(ids) >= 8:
                batch_ids.append(ids)
        comp = [compress(table, ids, cfg.budget) for ids in batch_ids]
        with torch.no_grad():
            t_emb, t_mask = _pad(
                [
                    embedder.base[torch.tensor(i, device=embedder.base.device)].float()
                    for i in batch_ids
                ],
                torch,
            )
            t_logits = model(inputs_embeds=t_emb.to(dtype), attention_mask=t_mask).logits.float()
        s_emb, s_mask = _pad([embedder(c) for c, _ in comp], torch)
        s_logits = model(inputs_embeds=s_emb.to(dtype), attention_mask=s_mask).logits.float()
        loss, n = 0.0, 0
        for i, (c, ends) in enumerate(comp):
            idx = torch.tensor(ends, device=s_logits.device)
            teacher = torch.log_softmax(t_logits[i, idx], -1)
            student = torch.log_softmax(s_logits[i, : len(c)], -1)
            loss = loss + (teacher.exp() * (teacher - student)).sum(-1).sum()
            n += len(c)
        loss = loss / n
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == cfg.train_steps - 1:
            history.append({"step": step, "kl_nats_per_position": float(loss)})
    return history


def target_nll(model, embedder, prompt_emb, target_ids: list[int], torch) -> float:
    """Total NLL in nats of base-token targets after a prompt given as embeddings."""
    dtype = next(model.parameters()).dtype
    tgt = torch.tensor(target_ids, device=prompt_emb.device)
    emb = torch.cat([prompt_emb, embedder.base[tgt[:-1]].float()], 0).unsqueeze(0)
    with torch.no_grad():
        logits = model(inputs_embeds=emb.to(dtype)).logits[0].float()
    logp = torch.log_softmax(logits[prompt_emb.shape[0] - 1 :], -1)
    return float(-logp[torch.arange(len(target_ids)), tgt].sum())


def run(cfg: InputOnlyConfig, root: Path | None = None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = root or repo_root()
    code = git_revision()
    rng = set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model.source, revision=cfg.model.revision)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.source, revision=cfg.model.revision, dtype=getattr(torch, cfg.model.dtype)
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    artifact = json.loads((root / cfg.merges_artifact).read_text(encoding="utf-8"))
    table = bpe.MergeTable([tuple(m) for m in artifact["merges"]], artifact["first_new_id"])
    if table.first_new_id != len(tok):
        raise ValueError("merge table was trained for a different tokenizer")
    embedder = Embedder(model, table, cfg.budget, torch)

    manifest = json.loads((root / cfg.fit_manifest).read_text(encoding="utf-8"))
    files = {v["variety"]: root / v["file"] for v in manifest["varieties"]}
    lines: list[str] = []
    for variety, n_chars in cfg.fit_parts.items():
        lines.extend(files[variety].read_text(encoding="utf-8")[:n_chars].split("\n"))
    lines = [ln for ln in lines if len(ln) >= 40]

    corpus = load_corpus(root / cfg.eval_manifest, root)
    corpus = corpus[(corpus["split"] == cfg.split) & corpus["variety"].isin(cfg.eval_varieties)]
    cluster_of = corpus.groupby("parallel_id")["cluster"].first()
    wide = corpus.pivot(index="parallel_id", columns="variety", values="text").dropna()
    wide = wide.iloc[rng.permutation(len(wide))[: cfg.max_eval_items]]

    items = []
    for pid, row in wide.iterrows():
        for variety in cfg.eval_varieties:
            ids = tok(row[variety], add_special_tokens=False).input_ids
            cut = int(len(ids) * cfg.prefix_fraction)
            while 0 < cut < len(ids) and not tok.decode(ids[cut : cut + 1]).startswith(" "):
                cut += 1
            if cut < 4 or len(ids) - cut < 4:
                continue
            items.append(
                {"parallel_id": pid, "variety": variety, "prefix": ids[:cut], "target": ids[cut:]}
            )

    def evaluate(rows, label: str) -> list[dict]:
        out = []
        for it in items:
            if label == "raw":
                prompt = embedder.base[torch.tensor(it["prefix"], device=device)].float()
                n_prompt = len(it["prefix"])
            else:
                comp, _ = compress(table, it["prefix"], cfg.budget)
                prompt = embedder(comp, rows)
                n_prompt = len(comp)
            nll = target_nll(model, embedder, prompt, it["target"], torch)
            out.append(
                {
                    "parallel_id": it["parallel_id"],
                    "variety": it["variety"],
                    "condition": label,
                    "prompt_tokens": n_prompt,
                    "target_tokens": len(it["target"]),
                    "nll_nats": nll,
                }
            )
        return out

    records = evaluate(None, "raw") + evaluate(embedder.mean_init, "mean_init")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    history = distill(model, tok, embedder, table, cfg, lines, rng, torch)
    train_seconds = time.perf_counter() - start
    distilled = embedder.new.detach()
    records += evaluate(distilled, "distilled")
    perm = torch.tensor(rng.permutation(cfg.budget), device=device)
    records += evaluate(distilled[perm], "permuted")
    per_item = pd.DataFrame(records)

    b = cfg.bootstrap
    rows = []
    for variety, df in per_item.groupby("variety"):
        wide_nll = df.pivot(index="parallel_id", columns="condition", values="nll_nats")
        wide_tok = df.pivot(index="parallel_id", columns="condition", values="prompt_tokens")
        tgt = (
            df[df["condition"] == "raw"]
            .set_index("parallel_id")["target_tokens"]
            .loc[wide_nll.index]
        )
        bits = wide_nll.div(tgt, axis=0) / np.log(2)
        for cond in ("mean_init", "distilled", "permuted"):
            clusters = cluster_of.loc[wide_nll.index].to_numpy()
            d = paired_mean_diff_ci(
                bits[cond].to_numpy(),
                bits["raw"].to_numpy(),
                stream(cfg.seed, "input_only", "bits", variety, cond),
                b.n_resamples,
                b.confidence,
                clusters=clusters,
            )
            r = paired_ratio_ci(
                wide_nll[cond].to_numpy(),
                wide_nll["raw"].to_numpy(),
                stream(cfg.seed, "input_only", "nll", variety, cond),
                b.n_resamples,
                b.confidence,
                clusters=clusters,
            )
            rows.append(
                {
                    "variety": variety,
                    "condition": cond,
                    "n_items": d.n,
                    "prompt_token_reduction": 1 - wide_tok[cond].sum() / wide_tok["raw"].sum(),
                    "raw_bits_per_target_token": float(bits["raw"].mean()),
                    "delta_bits_per_target_token": d.estimate,
                    "delta_low": d.low,
                    "delta_high": d.high,
                    "nll_ratio": r.estimate,
                    "nll_ratio_low": r.low,
                    "nll_ratio_high": r.high,
                }
            )
    summary = pd.DataFrame(rows)

    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    per_item.to_csv(out / "per_item.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_curve.csv", index=False)
    write_json(
        out / "run.json",
        {
            "experiment": cfg.experiment,
            "kind": cfg.kind,
            "hypothesis": cfg.hypothesis,
            "baseline": cfg.baseline,
            "go_no_go": cfg.go_no_go,
            "created_utc": utc_now(),
            "config_hash": config_hash(cfg),
            "config": cfg.model_dump(mode="json"),
            "code": code,
            "hardware": hardware_info(),
            "packages": package_versions(("torch", "transformers", "tokenizers")),
            "trained_parameters": int(embedder.new.numel()),
            "train_seconds": train_seconds,
            "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20
            if device == "cuda"
            else None,
            "n_fit_lines": len(lines),
            "artifacts": ["per_item.csv", "summary.csv", "training_curve.csv", "run.json"],
        },
    )
    return {"output_dir": str(out), "summary": summary, "history": history}
