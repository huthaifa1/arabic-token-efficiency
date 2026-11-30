"""Markdown and CSV summary tables."""

from __future__ import annotations

import pandas as pd


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(v) -> str:
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def parity_matrix(parity: pd.DataFrame, value: str = "token_ratio") -> pd.DataFrame:
    wide = parity.pivot(index="tokenizer", columns="variety", values=value)
    wide = wide.loc[wide.mean(axis=1).sort_values().index]
    return wide.reset_index()


def with_ci(df: pd.DataFrame, value: str, digits: int = 2, percent: bool = False) -> pd.Series:
    scale = 100 if percent else 1
    suffix = "%" if percent else ""
    return df.apply(
        lambda r: (
            f"{r[value] * scale:.{digits}f}{suffix} "
            f"[{r['ci_low'] * scale:.{digits}f}, {r['ci_high'] * scale:.{digits}f}]"
        ),
        axis=1,
    )
