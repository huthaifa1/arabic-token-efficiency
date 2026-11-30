"""Build tokenizer-fitting corpora from natively authored text.

Fitting text is kept apart from evaluation text: it lives in its own
directory, has its own manifest, and every sentence that also occurs in an
evaluation corpus (either split) is dropped before fitting.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from ..config import StrictModel, config_hash, load_yaml
from ..datasets.dedup import bucket, dedup_key
from ..normalization import chars as C
from ..utils import git_revision, repo_root, sha256_file, utc_now, write_json

_SENTENCE_END = re.compile(f"[.!?{C.ARABIC_QUESTION}\n]+")


class FitFile(StrictModel):
    path: str = Field(description="path under data/raw/fit")
    sha256: str
    url: str


class FitSource(StrictModel):
    variety: str
    kind: Literal["wikipedia_parquet", "text_lines"]
    license: str
    provenance: str
    authored: Literal["native", "native-with-bot-content"]
    files: list[FitFile]
    target_chars: int
    min_doc_chars: int = 0
    max_doc_chars: int = 5000
    reserve_eval_percent: int = Field(
        default=0,
        description="skip lines whose hash bucket is below this (reserved for evaluation)",
    )


class FitCorpusConfig(StrictModel):
    name: str
    version: str
    seed: int = 20261129
    evaluation_manifests: list[str]
    sources: list[FitSource]


def load_config(path: str | Path) -> FitCorpusConfig:
    return FitCorpusConfig.model_validate(load_yaml(path))


def _documents(source: FitSource, raw: Path) -> list[str]:
    docs: list[str] = []
    for f in source.files:
        path = raw / f.path
        digest = sha256_file(path)
        if digest != f.sha256:
            raise ValueError(f"{path} sha256 {digest} != expected {f.sha256}")
        if source.kind == "wikipedia_parquet":
            docs.extend(pd.read_parquet(path, columns=["text"])["text"].tolist())
        else:
            docs.extend(path.read_text(encoding="utf-8").split("\n"))
    return docs


def _evaluation_keys(root: Path, manifests: list[str]) -> set[str]:
    keys: set[str] = set()
    for m in manifests:
        manifest = json.loads((root / m).read_text(encoding="utf-8"))
        texts = pd.read_parquet(root / manifest["corpus_file"], columns=["text"])["text"]
        for text in texts:
            for sentence in _SENTENCE_END.split(text):
                key = dedup_key(sentence)
                if len(key) >= 25:
                    keys.add(key)
    return keys


def select(docs: list[str], source: FitSource, rng: np.random.Generator, eval_keys: set[str]):
    """Sample documents until the character target is met, dropping evaluation sentences."""
    lines: list[str] = []
    total = dropped = used = reserved = 0
    for i in rng.permutation(len(docs)):
        doc = docs[int(i)].strip()
        if len(doc) < max(source.min_doc_chars, 1):
            continue
        used += 1
        body = doc[: source.max_doc_chars]
        if len(doc) > source.max_doc_chars:
            # Drop the line cut by the length cap, so no partial line enters the fitting text.
            body = body[: body.rfind("\n")] if "\n" in body else ""
        for line in body.split("\n"):
            line = " ".join(line.split())
            if not line:
                continue
            if source.reserve_eval_percent and bucket(line) < source.reserve_eval_percent:
                reserved += 1
                continue
            if any(dedup_key(s) in eval_keys for s in _SENTENCE_END.split(line)):
                dropped += 1
                continue
            lines.append(line)
            total += len(line)
        if total >= source.target_chars:
            break
    return lines, {
        "documents_used": used,
        "chars": total,
        "lines_dropped_as_evaluation_text": dropped,
        "lines_reserved_for_evaluation": reserved,
    }


def build(cfg: FitCorpusConfig, root: Path | None = None) -> dict:
    root = root or repo_root()
    raw = root / "data" / "raw" / "fit"
    out_dir = root / "data" / "processed" / "fit" / f"{cfg.name}-{cfg.version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_keys = _evaluation_keys(root, cfg.evaluation_manifests)
    entries = []
    for i, source in enumerate(cfg.sources):
        rng = np.random.default_rng(cfg.seed + i)
        lines, stats = select(_documents(source, raw), source, rng, eval_keys)
        path = out_dir / f"{source.variety}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        entries.append(
            {
                "variety": source.variety,
                "file": str(path.relative_to(root)),
                "sha256": sha256_file(path),
                "license": source.license,
                "provenance": source.provenance,
                "authored": source.authored,
                "sources": [f.model_dump() for f in source.files],
            }
            | stats
        )
    manifest = {
        "name": cfg.name,
        "version": cfg.version,
        "purpose": "tokenizer fitting only; never used for evaluation",
        "created_utc": utc_now(),
        "config_hash": config_hash(cfg),
        "code": git_revision(),
        "evaluation_sentence_keys_checked": len(eval_keys),
        "varieties": entries,
    }
    manifest_path = root / "data" / "manifests" / f"fit-{cfg.name}-{cfg.version}.json"
    write_json(manifest_path, manifest)
    return manifest
