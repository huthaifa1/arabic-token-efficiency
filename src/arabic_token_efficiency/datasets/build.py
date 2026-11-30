"""Build a versioned corpus from configured sources and write its manifest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import (
    ConlluSource,
    CorpusConfig,
    FloresSource,
    HubFileSource,
    ParallelHubSource,
    ReservedLinesSource,
    SeedSource,
    config_hash,
)
from ..utils import git_revision, repo_root, sha256_file, utc_now, write_json
from . import conllu, flores, hub, local, seed
from .dedup import near_duplicate_pairs
from .schema import COLUMNS, validate_frame


def _load_sources(cfg: CorpusConfig, root: Path) -> pd.DataFrame:
    raw_dir = root / "data" / "raw"
    frames = []
    for i, source in enumerate(cfg.sources):
        if isinstance(source, FloresSource):
            frames.append(flores.load(source, raw_dir))
        elif isinstance(source, HubFileSource):
            frames.append(hub.load(source, raw_dir, cfg.seed + i))
        elif isinstance(source, ParallelHubSource):
            frames.append(hub.load_parallel(source, raw_dir, cfg.seed + i))
        elif isinstance(source, ConlluSource):
            frames.append(conllu.load(source, raw_dir))
        elif isinstance(source, ReservedLinesSource):
            frames.append(local.load(source, raw_dir, cfg.seed + i))
        elif isinstance(source, SeedSource):
            frames.append(seed.load(root / source.path))
    return pd.concat(frames, ignore_index=True)


def remove_cross_split_leakage(
    df: pd.DataFrame,
    threshold: float,
    containment: float | None = None,
    containment_min_chars: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """Drop dev samples that leak into the held-out set.

    Three checks, all resolved by removing from *dev* so the held-out set stays fixed:
      1. shared source documents (when a source records them),
      2. exact and near-duplicate texts within the same variety,
      3. for parallel data, the whole parallel group is removed if any member leaks.
    """
    dev, held = df[df["split"] == "dev"], df[df["split"] == "heldout"]
    leaking_ids: set[str] = set()

    held_docs = set(held["document"].dropna())
    shared_docs = dev[dev["document"].isin(held_docs)]
    leaking_ids.update(shared_docs["sample_id"])

    near_dup_examples = []
    for variety, dev_v in dev.groupby("variety"):
        held_v = held[held["variety"] == variety]
        if held_v.empty:
            continue
        pairs = near_duplicate_pairs(
            list(dev_v["text"]),
            list(held_v["text"]),
            threshold,
            containment=containment,
            containment_min_shingles=max(1, containment_min_chars - 4),
        )
        for i, j, sim in pairs:
            leaking_ids.add(dev_v["sample_id"].iat[i])
            if len(near_dup_examples) < 20:
                near_dup_examples.append(
                    {
                        "dev": dev_v["sample_id"].iat[i],
                        "heldout": held_v["sample_id"].iat[j],
                        "jaccard": round(sim, 3),
                    }
                )

    leaking = dev[dev["sample_id"].isin(leaking_ids)]
    groups = set(leaking["parallel_id"].dropna())
    drop = dev["sample_id"].isin(leaking_ids) | dev["parallel_id"].isin(groups)
    kept = pd.concat([dev[~drop], held], ignore_index=True)
    report = {
        "threshold": threshold,
        "containment_threshold": containment,
        "dev_samples_sharing_documents_with_heldout": len(shared_docs),
        "dev_samples_near_duplicate_of_heldout": int(len(leaking_ids) - len(shared_docs)),
        "parallel_groups_removed_from_dev": len(groups),
        "dev_samples_removed": int(drop.sum()),
        "examples": near_dup_examples,
    }
    return kept, report


def build(cfg: CorpusConfig, root: Path | None = None) -> dict:
    root = root or repo_root()
    df = _load_sources(cfg, root)
    df, leakage = remove_cross_split_leakage(
        df, cfg.near_duplicate_threshold, cfg.containment_threshold, cfg.containment_min_chars
    )
    df = df[COLUMNS].sort_values("sample_id", kind="stable").reset_index(drop=True)
    validate_frame(df)

    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.name}-{cfg.version}.parquet"
    df.to_parquet(out_path, index=False)

    counts = (
        df.groupby(["split", "variety", "source"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records")
    )
    manifest = {
        "name": cfg.name,
        "version": cfg.version,
        "created_utc": utc_now(),
        "config_hash": config_hash(cfg),
        "config": cfg.model_dump(mode="json", by_alias=True),
        "code": git_revision(),
        "corpus_file": str(out_path.relative_to(root)),
        "corpus_sha256": sha256_file(out_path),
        "n_samples": len(df),
        "counts": counts,
        "licenses": sorted(df["license"].unique()),
        "leakage_report": leakage,
    }
    manifest_path = root / cfg.manifest_dir / f"{cfg.name}-{cfg.version}.json"
    write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path.relative_to(root))
    return manifest


def load_corpus(manifest_path: Path, root: Path | None = None, verify: bool = True) -> pd.DataFrame:
    """Load a built corpus, refusing to proceed if the file does not match its manifest."""
    import json

    root = root or repo_root()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    path = root / manifest["corpus_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; rebuild it with `ate corpus build` using the manifest's config"
        )
    if verify and sha256_file(path) != manifest["corpus_sha256"]:
        raise ValueError(f"{path} does not match the sha256 recorded in {manifest_path}")
    return pd.read_parquet(path)
