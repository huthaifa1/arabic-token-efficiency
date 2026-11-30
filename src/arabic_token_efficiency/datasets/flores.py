"""FLORES-200 loader (Arabic varieties, romanised MSA and English).

FLORES-200 is CC BY-SA 4.0. Its two public splits come from disjoint source
articles, so we map `dev` to our development set and `devtest` to our held-out
set. Sentences are aligned by line number across languages, which gives
meaning-parallel samples for paired comparisons.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import FloresSource
from ..utils import sha256_file

_SPLITS = {"dev": "dev", "devtest": "heldout"}


class ChecksumError(RuntimeError):
    pass


def fetch(source: FloresSource, raw_dir: Path) -> Path:
    """Download (if needed), verify and extract the tarball. Returns the dataset root."""
    target_dir = raw_dir / "flores200"
    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "flores200_dataset.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(source.url, archive)
    digest = sha256_file(archive)
    if digest != source.sha256:
        raise ChecksumError(f"{archive} sha256 {digest} != expected {source.sha256}")
    root = target_dir / "flores200_dataset"
    if not root.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(target_dir, filter="data")
    return root


def load(source: FloresSource, raw_dir: Path) -> pd.DataFrame:
    root = fetch(source, raw_dir)
    rows = []
    for flores_split, split in _SPLITS.items():
        meta = pd.read_csv(root / f"metadata_{flores_split}.tsv", sep="\t", quoting=3)
        for code, variety in source.varieties.items():
            path = root / flores_split / f"{code}.{flores_split}"
            lines = path.read_text(encoding="utf-8").split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            if len(lines) != len(meta):
                raise ValueError(f"{path}: {len(lines)} lines but {len(meta)} metadata rows")
            for i, text in enumerate(lines):
                rows.append(
                    {
                        "sample_id": f"flores200:{code}:{flores_split}:{i}",
                        "text": text,
                        "variety": variety,
                        "script": code.split("_")[1],
                        "source": f"flores200/{code}",
                        "register": "translated-encyclopedic",
                        "domain": f"{meta['domain'].iat[i]}/{meta['topic'].iat[i]}",
                        "split": split,
                        "parallel_id": f"flores200:{flores_split}:{i}",
                        "license": "CC-BY-SA-4.0",
                        "validated": True,
                        "document": meta["URL"].iat[i],
                        "cluster": meta["URL"].iat[i],
                    }
                )
    return pd.DataFrame(rows)
