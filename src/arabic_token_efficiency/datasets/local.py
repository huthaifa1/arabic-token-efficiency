"""Evaluation samples reserved from a local text file by stable hash bucket."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ReservedLinesSource
from ..utils import sha256_file
from .dedup import bucket, exact_duplicate_mask


def select(lines: list[str], source: ReservedLinesSource, seed: int) -> pd.DataFrame:
    half = source.reserve_percent / 2
    rows = []
    texts = [" ".join(ln.split()) for ln in lines]
    texts = [t for t in texts if source.min_chars <= len(t) <= source.max_chars]
    texts = [t for t, dup in zip(texts, exact_duplicate_mask(texts), strict=True) if not dup]
    rng = np.random.default_rng(seed)
    per_split = {"heldout": 0, "dev": 0}
    for i in rng.permutation(len(texts)):
        text = texts[int(i)]
        b = bucket(text)
        if b >= source.reserve_percent:
            continue
        split = "heldout" if b < half else "dev"
        if per_split[split] >= source.max_samples_per_split:
            continue
        per_split[split] += 1
        rows.append(
            {
                "sample_id": f"{source.name}:{int(i)}",
                "text": text,
                "variety": source.variety,
                "script": source.script,
                "source": source.name,
                "register": source.register_,
                "domain": "",
                "split": split,
                "parallel_id": None,
                "license": source.license,
                "validated": True,
                "document": None,
                "cluster": f"{source.name}:{int(i)}",
            }
        )
    return pd.DataFrame(rows)


def load(source: ReservedLinesSource, raw_dir: Path, seed: int) -> pd.DataFrame:
    path = raw_dir / source.path
    digest = sha256_file(path)
    if digest != source.sha256:
        raise ValueError(f"{path} sha256 {digest} != expected {source.sha256}")
    if source.format == "wikipedia_parquet":
        docs = pd.read_parquet(path, columns=["text"])["text"]
        lines = [ln for doc in docs if len(doc) >= source.min_doc_chars for ln in doc.split("\n")]
    else:
        lines = path.read_text(encoding="utf-8").split("\n")
    return select(lines, source, seed)
