"""Tiny project-authored sample tracked in git, for offline tests and smoke runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import Sample


def load(path: Path) -> pd.DataFrame:
    raw = pd.read_json(path, lines=True, dtype=False)
    rows = []
    for rec in raw.to_dict(orient="records"):
        rec = {k: v for k, v in rec.items() if not (isinstance(v, float) and pd.isna(v))}
        row = Sample.model_validate(rec).model_dump(by_alias=True) | {"document": None}
        row["cluster"] = row["cluster"] or row["parallel_id"] or row["sample_id"]
        rows.append(row)
    return pd.DataFrame(rows)
