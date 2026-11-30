"""Tokenization-efficiency metrics.

Terminology
    fertility   tokens per whitespace-delimited word
    parity      tokens for a text divided by tokens for its meaning-equivalent
                reference (English here); a tokenizer-level cost premium, not an
                inference-cost measurement
"""

from __future__ import annotations

import pandas as pd

LENGTH_COLUMNS = ["n_words", "n_chars", "n_bytes"]


def text_lengths(texts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n_words": texts.str.split().str.len(),
            "n_chars": texts.str.len(),
            "n_bytes": texts.map(lambda t: len(t.encode("utf-8"))),
        },
        index=texts.index,
    )


def aggregate(per_sample: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Corpus-level ratios (sum of tokens over sum of units) and per-sample distribution."""
    g = per_sample.groupby(by, sort=True)
    sums = g[["n_tokens", *LENGTH_COLUMNS]].sum()
    out = pd.DataFrame(
        {
            "n_samples": g.size(),
            "tokens_total": sums["n_tokens"],
            "tokens_per_sample_mean": g["n_tokens"].mean(),
            "tokens_per_sample_median": g["n_tokens"].median(),
            "tokens_per_sample_p95": g["n_tokens"].quantile(0.95),
            "tokens_per_sample_max": g["n_tokens"].max(),
            "tokens_per_word": sums["n_tokens"] / sums["n_words"],
            "tokens_per_char": sums["n_tokens"] / sums["n_chars"],
            "tokens_per_byte": sums["n_tokens"] / sums["n_bytes"],
            "chars_per_token": sums["n_chars"] / sums["n_tokens"],
        }
    )
    return out.reset_index()
