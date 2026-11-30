"""Static figures for reports and papers (PNG and PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894"]
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", "#efefef", "#c9302f"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def _save(fig, path: Path) -> list[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = [path.with_suffix(".png"), path.with_suffix(".pdf")]
    for p in outputs:
        fig.savefig(p)
    plt.close(fig)
    return outputs


def parity_heatmap(
    parity: pd.DataFrame, path: Path, title: str, variety_order: list[str] | None = None
) -> list[Path]:
    """Tokenizer x variety grid of token ratios, diverging around 1 (= reference cost)."""
    wide = parity.pivot(index="tokenizer", columns="variety", values="token_ratio")
    wide = wide.loc[wide.mean(axis=1).sort_values().index]
    if variety_order:
        wide = wide[[v for v in variety_order if v in wide.columns]]
    values = wide.to_numpy()
    spread = max(values.max() - 1, 1 - values.min(), 0.05)
    norm = TwoSlopeNorm(vmin=min(values.min(), 0.95), vcenter=1, vmax=max(values.max(), 1.05))
    fig, ax = plt.subplots(figsize=(1.6 + 0.78 * wide.shape[1], 0.9 + 0.34 * wide.shape[0]))
    im = ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(range(wide.shape[1]), wide.columns, rotation=35, ha="right")
    ax.set_yticks(range(wide.shape[0]), wide.index)
    ax.set_xticks(np.arange(-0.5, wide.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, wide.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            v = values[i, j]
            strong = abs(v - 1) > 0.6 * spread
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if strong else INK,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    ax.set_title(title)
    return _save(fig, path)


def interval_dotplot(
    df: pd.DataFrame,
    path: Path,
    title: str,
    xlabel: str,
    label_col: str,
    value_col: str,
    facet_col: str | None = None,
    reference: float | None = 0.0,
    percent: bool = False,
) -> list[Path]:
    """Point estimates with confidence intervals; one panel per facet value."""
    facets = [None] if facet_col is None else list(dict.fromkeys(df[facet_col]))
    labels = list(dict.fromkeys(df[label_col]))
    scale = 100 if percent else 1
    fig, axes = plt.subplots(
        1,
        len(facets),
        figsize=(2.2 + 2.3 * len(facets), 0.9 + 0.27 * len(labels)),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    for ax, facet in zip(axes[0], facets, strict=False):
        part = df if facet is None else df[df[facet_col] == facet]
        part = part.set_index(label_col).reindex(labels)
        y = np.arange(len(labels))
        x = part[value_col].to_numpy() * scale
        err = np.vstack(
            [x - part["ci_low"].to_numpy() * scale, part["ci_high"].to_numpy() * scale - x]
        )
        ax.errorbar(
            x,
            y,
            xerr=err,
            fmt="o",
            color=SERIES[0],
            ecolor=SERIES[0],
            markersize=5,
            elinewidth=1.5,
            capsize=0,
        )
        if reference is not None:
            ax.axvline(reference * scale, color=INK_SECONDARY, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        if facet is not None:
            ax.set_title(str(facet), fontweight="normal", fontsize=9)
        ax.set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10, color=INK)
    fig.tight_layout()
    return _save(fig, path)


def length_ecdf(
    per_sample: pd.DataFrame, path: Path, title: str, tokenizer: str, varieties: list[str]
) -> list[Path]:
    """Empirical CDF of tokens per sample for up to three varieties under one tokenizer."""
    if len(varieties) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} varieties per panel")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    df = per_sample[per_sample["tokenizer"] == tokenizer]
    for color, variety in zip(SERIES, varieties, strict=False):
        x = np.sort(df.loc[df["variety"] == variety, "n_tokens"].to_numpy())
        ax.step(
            x,
            np.arange(1, len(x) + 1) / len(x),
            where="post",
            color=color,
            linewidth=2,
            label=variety,
        )
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("tokens per sentence")
    ax.set_ylabel("cumulative share of sentences")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(title)
    return _save(fig, path)
