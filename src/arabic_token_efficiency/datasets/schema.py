"""Record schema for corpus samples and its validation."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

Split = Literal["dev", "heldout"]

COLUMNS = [
    "sample_id",
    "text",
    "variety",
    "script",
    "source",
    "register",
    "domain",
    "split",
    "parallel_id",
    "license",
    "validated",
    "cluster",
]


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    sample_id: str
    text: str
    variety: str
    script: Literal["Arab", "Latn", "Mixed"]
    source: str
    register_: str = Field(alias="register")
    domain: str = ""
    split: Split
    parallel_id: str | None = None
    license: str
    validated: bool = True
    cluster: str | None = None

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty text")
        return v


class CorpusValidationError(ValueError):
    pass


def validate_frame(df: pd.DataFrame) -> None:
    """Structural checks that every built corpus must pass."""
    problems: list[str] = []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise CorpusValidationError(f"missing columns: {missing}")
    if df["sample_id"].duplicated().any():
        problems.append("duplicate sample_id values")
    if (df["text"].str.strip().str.len() == 0).any():
        problems.append("empty texts")
    for col in ("variety", "script", "source", "register", "split", "license", "cluster"):
        if df[col].isna().any() or (df[col] == "").any():
            problems.append(f"missing values in '{col}'")
    if not set(df["split"]).issubset({"dev", "heldout"}):
        problems.append("unknown split labels")
    paired = df[df["parallel_id"].notna()]
    if not paired.empty:
        if paired.groupby("parallel_id")["split"].nunique().gt(1).any():
            problems.append("a parallel group spans both splits")
        if paired.duplicated(["parallel_id", "variety"]).any():
            problems.append("a parallel group has two samples for one variety")
    if problems:
        raise CorpusValidationError("; ".join(problems))
