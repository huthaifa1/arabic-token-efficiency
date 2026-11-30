"""Token savings and change statistics for normalization profiles.

Token savings and the change statistics reported here describe *what a
transform does to the text and its token count*. They are not evidence that
meaning is preserved; that needs the downstream evaluation described in
docs/EXPERIMENT_PROTOCOL.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BenchmarkConfig, config_hash
from ..datasets import load_corpus
from ..normalization import Pipeline
from ..tokenizers import load
from ..utils import (
    git_revision,
    hardware_info,
    package_versions,
    repo_root,
    set_seed,
    utc_now,
    write_json,
)
from .stats import paired_ratio_ci, stream


def change_statistics(raw: pd.Series, normalized: pd.Series) -> dict:
    changed = raw != normalized
    raw_types = set(w for t in raw for w in t.split())
    norm_types = set(w for t in normalized for w in t.split())
    raw_chars = int(raw.str.len().sum())
    return {
        "n_samples": len(raw),
        "samples_changed": int(changed.sum()),
        "samples_changed_fraction": float(changed.mean()),
        "chars_removed_fraction": 1 - int(normalized.str.len().sum()) / raw_chars,
        "word_types_before": len(raw_types),
        "word_types_after": len(norm_types),
        "word_types_merged_fraction": 1 - len(norm_types) / len(raw_types),
    }


def run(cfg: BenchmarkConfig, root: Path | None = None) -> dict:
    root = root or repo_root()
    code = git_revision()
    set_seed(cfg.seed)
    if not cfg.normalization_profiles:
        raise ValueError("config has no normalization_profiles")
    corpus = load_corpus(root / cfg.corpus_manifest, root)
    corpus = corpus[corpus["split"] == cfg.split].reset_index(drop=True)
    groups = corpus.groupby(["variety", "source"], sort=True).indices
    clusters = corpus["cluster"].to_numpy()

    pipelines = [Pipeline(p.transforms, name=p.name) for p in cfg.normalization_profiles]
    normalized = {p.name: corpus["text"].map(p) for p in pipelines}

    change_rows = []
    for p in pipelines:
        for (variety, source), idx in groups.items():
            stats = change_statistics(corpus["text"].iloc[idx], normalized[p.name].iloc[idx])
            change_rows.append(
                {
                    "profile": p.name,
                    "max_risk": p.max_risk,
                    "canonical_only": p.canonical_only,
                    "variety": variety,
                    "source": source,
                }
                | stats
            )

    b = cfg.bootstrap
    saving_rows = []
    for spec in cfg.tokenizers:
        tok = load(spec)
        raw_counts = np.array(tok.count_many(list(corpus["text"])))
        for p in pipelines:
            norm_text = normalized[p.name]
            changed = (norm_text != corpus["text"]).to_numpy()
            norm_counts = raw_counts.copy()
            norm_counts[changed] = tok.count_many(list(norm_text[changed]))
            for (variety, source), idx in groups.items():
                ci = paired_ratio_ci(
                    norm_counts[idx],
                    raw_counts[idx],
                    stream(cfg.seed, "norm", spec.name, p.name, variety, source),
                    b.n_resamples,
                    b.confidence,
                    clusters=clusters[idx],
                )
                saving_rows.append(
                    {
                        "tokenizer": spec.name,
                        "profile": p.name,
                        "max_risk": p.max_risk,
                        "variety": variety,
                        "source": source,
                        "n_samples": ci.n,
                        "tokens_raw": int(raw_counts[idx].sum()),
                        "tokens_normalized": int(norm_counts[idx].sum()),
                        "token_saving": 1 - ci.estimate,
                        "ci_low": 1 - ci.high,
                        "ci_high": 1 - ci.low,
                        "samples_with_more_tokens": int((norm_counts[idx] > raw_counts[idx]).sum()),
                    }
                )

    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    savings = pd.DataFrame(saving_rows)
    changes = pd.DataFrame(change_rows)
    savings.to_csv(out / "token_savings.csv", index=False)
    changes.to_csv(out / "change_statistics.csv", index=False)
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
            "packages": package_versions(("tokenizers", "transformers", "tiktoken")),
            "n_samples": len(corpus),
            "artifacts": ["token_savings.csv", "change_statistics.csv", "run.json"],
        },
    )
    return {"output_dir": str(out), "savings": savings, "changes": changes}
