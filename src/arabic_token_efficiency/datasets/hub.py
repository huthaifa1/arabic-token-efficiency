"""Loader for a single pinned data file on the Hugging Face Hub."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import HubFileSource, ParallelHubSource
from ..utils import sha256_file
from .dedup import exact_duplicate_mask

_READERS = {
    ".parquet": pd.read_parquet,
    ".csv": pd.read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t", quoting=3),
    ".jsonl": lambda p: pd.read_json(p, lines=True),
    ".json": pd.read_json,
}


def _verify(path: Path, expected: str) -> None:
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"{path} sha256 {digest} != expected {expected}")


def read_table(path: Path) -> pd.DataFrame:
    try:
        reader = _READERS[path.suffix]
    except KeyError:
        raise ValueError(f"unsupported file type: {path.suffix}") from None
    return reader(path)


def select(table: pd.DataFrame, source: HubFileSource, seed: int) -> pd.DataFrame:
    """Filter, de-duplicate, subsample and split one source table deterministically."""
    df = table
    if source.label_column is not None:
        df = df[df[source.label_column].astype(str).isin(source.label_values or [])]
    column = df[source.text_column].dropna()
    if source.join_tokens:
        drop = re.compile(source.drop_tokens_matching) if source.drop_tokens_matching else None
        column = column.map(
            lambda toks: " ".join(t for t in map(str, toks) if not (drop and drop.search(t)))
        )
    texts = column.astype(str).str.strip()
    texts = texts[texts.str.len() >= source.min_chars]
    texts = texts[~np.array(exact_duplicate_mask(texts), dtype=bool)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))[: source.max_samples]
    n_heldout = int(round(len(order) * source.heldout_fraction))
    rows = []
    for rank, pos in enumerate(order):
        rows.append(
            {
                "sample_id": f"{source.name}:{texts.index[pos]}",
                "text": texts.iat[pos],
                "variety": source.variety,
                "script": source.script,
                "source": f"{source.repo_id}@{source.revision[:8]}/{source.filename}",
                "register": source.register_,
                "domain": "",
                "split": "heldout" if rank < n_heldout else "dev",
                "parallel_id": None,
                "license": source.license,
                "validated": True,
                "document": None,
                "cluster": f"{source.name}:{texts.index[pos]}",
            }
        )
    return pd.DataFrame(rows)


def load(source: HubFileSource, raw_dir: Path, seed: int) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        revision=source.revision,
        repo_type="dataset",
        local_dir=raw_dir / "hub" / source.name,
    )
    _verify(Path(local), source.sha256)
    return select(read_table(Path(local)), source, seed)


_SCRIPTS = {"eng": "Latn"}


def select_parallel(table: pd.DataFrame, source: ParallelHubSource, seed: int) -> pd.DataFrame:
    """Keep items present in every requested variety, then sample and split whole items."""
    df = table[table[source.variety_column].isin(source.varieties)].copy()
    df["_group"] = df[source.group_columns].astype(str).agg("/".join, axis=1)
    df["_text"] = df[source.text_column].astype(str).str.strip()
    df = df[df["_text"].str.len() > 0].drop_duplicates(["_group", source.variety_column])
    complete = df.groupby("_group")[source.variety_column].nunique() == len(source.varieties)
    groups = sorted(complete[complete].index)
    rng = np.random.default_rng(seed)
    chosen = [groups[i] for i in rng.permutation(len(groups))[: source.max_groups]]
    n_heldout = int(round(len(chosen) * source.heldout_fraction))
    split_of = {g: ("heldout" if rank < n_heldout else "dev") for rank, g in enumerate(chosen)}
    df = df[df["_group"].isin(split_of)]
    rows = []
    for rec in df.to_dict("records"):
        variety = source.varieties[rec[source.variety_column]]
        rows.append(
            {
                "sample_id": f"{source.name}:{rec['_group']}:{variety}",
                "text": rec["_text"],
                "variety": variety,
                "script": _SCRIPTS.get(variety, "Arab"),
                "source": f"{source.repo_id}@{source.revision[:8]}",
                "register": source.register_,
                "domain": str(rec.get("domain", "")),
                "split": split_of[rec["_group"]],
                "parallel_id": f"{source.name}:{rec['_group']}",
                "license": source.license,
                "validated": True,
                "document": None,
                "cluster": f"{source.name}:{rec.get(source.cluster_column, rec['_group'])}",
            }
        )
    return pd.DataFrame(rows)


def load_parallel(source: ParallelHubSource, raw_dir: Path, seed: int) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        revision=source.revision,
        repo_type="dataset",
        local_dir=raw_dir / "hub" / source.name,
    )
    _verify(Path(local), source.sha256)
    return select_parallel(read_table(Path(local)), source, seed)
