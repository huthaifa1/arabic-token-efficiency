"""Sentence text from CoNLL-U treebank files fetched from pinned, checksummed URLs."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import ConlluSource
from ..utils import sha256_file
from .dedup import exact_duplicate_mask

_SENT_ID = "# sent_id = "
_TEXT = "# text = "


def parse(content: str) -> list[tuple[str, str]]:
    """Return (sent_id, text) pairs; sentences without an id get a positional one."""
    out: list[tuple[str, str]] = []
    sent_id: str | None = None
    for line in content.splitlines():
        if line.startswith(_SENT_ID):
            sent_id = line[len(_SENT_ID) :].strip()
        elif line.startswith(_TEXT):
            out.append((sent_id or f"s{len(out)}", line[len(_TEXT) :].strip()))
            sent_id = None
    return out


def select(sentences: list[tuple[str, str]], source: ConlluSource, split: str) -> pd.DataFrame:
    drop = re.compile(source.drop_if_matches)
    kept = [(i, t) for i, t in sentences if len(t) >= source.min_chars and not drop.search(t)]
    mask = exact_duplicate_mask(t for _, t in kept)
    rows = [
        {
            "sample_id": f"{source.name}:{split}:{sent_id}",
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
            "cluster": f"{source.name}:{split}:{sent_id}",
        }
        for (sent_id, text), dup in zip(kept, mask, strict=True)
        if not dup
    ]
    return pd.DataFrame(rows).drop_duplicates("sample_id")


def load(source: ConlluSource, raw_dir: Path) -> pd.DataFrame:
    target = raw_dir / "conllu" / source.name
    target.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, pinned in source.files.items():
        path = target / pinned.url.rsplit("/", 1)[1]
        if not path.exists():
            urllib.request.urlretrieve(pinned.url, path)
        digest = sha256_file(path)
        if digest != pinned.sha256:
            raise ValueError(f"{path} sha256 {digest} != expected {pinned.sha256}")
        frames.append(select(parse(path.read_text(encoding="utf-8")), source, split))
    return pd.concat(frames, ignore_index=True)
