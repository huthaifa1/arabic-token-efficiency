"""Report sections for the vocabulary studies."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import plots
from .tables import to_markdown


def _header(run_dir: Path) -> str:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    state = "dirty tree" if run["code"]["dirty"] else "clean tree"
    return (
        f"Experiment `{run['experiment']}` ({run['kind']}), config hash `{run['config_hash']}`, "
        f"commit `{run['code']['commit'][:7]}` ({state}), {run.get('n_samples', 'n/a')} dev samples."
    )


def _pct(df: pd.DataFrame, index, columns, order_cols=None, order_rows=None) -> pd.DataFrame:
    t = 100 * df.pivot_table(index=index, columns=columns, values="reduction")
    if order_cols:
        t = t[[c for c in order_cols if c in t.columns]]
    if order_rows:
        t = t.loc[[r for r in order_rows if r in t.index]]
    return t.reset_index()


def budget_curves(
    summary: pd.DataFrame, path: Path, title: str, fits: list[str], panels: list[tuple[str, str]]
) -> list[Path]:
    """Token reduction against budget, one panel per evaluation variety, up to three fits."""
    if len(fits) > len(plots.SERIES):
        raise ValueError("at most three series per panel")
    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.9 * len(panels), 3.0), sharey=True, squeeze=False
    )
    for ax, (corpus, variety) in zip(axes[0], panels, strict=True):
        part = summary[(summary["corpus"] == corpus) & (summary["variety"] == variety)]
        for color, fit in zip(plots.SERIES, fits, strict=False):
            line = part[part["fit"] == fit].sort_values("budget")
            ax.plot(
                line["budget"],
                100 * line["reduction"],
                color=color,
                linewidth=2,
                marker="o",
                markersize=4,
                label=fit,
            )
            ax.fill_between(
                line["budget"],
                100 * line["ci_low"],
                100 * line["ci_high"],
                color=color,
                alpha=0.15,
                linewidth=0,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(part["budget"].unique()))
        ax.set_xticklabels(
            [f"{b // 1024}k" if b >= 1024 else str(b) for b in sorted(part["budget"].unique())],
            rotation=45,
            ha="right",
        )
        ax.grid(color=plots.GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title(variety, fontweight="normal", fontsize=9)
        ax.set_xlabel("added tokens")
    axes[0][0].set_ylabel("token reduction (%)")
    axes[0][-1].legend(
        frameon=False, title="fitted on", fontsize=8, title_fontsize=8, loc="upper left"
    )
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10, color=plots.INK)
    fig.tight_layout()
    return plots._save(fig, path)


def ceiling_section(run_dir: Path, fig_dir: Path, base: str = "qwen2.5") -> str:
    s = pd.read_csv(run_dir / "summary.csv")
    diag = pd.read_csv(run_dir / "diagnostics.csv")
    m = s[(s["method"] == "merge_ext") & (s["base"] == base)]
    native = ["syrian_native", "lebanese_native", "palestinian_native", "jordanian_native"]
    translated = [
        "msa",
        "levantine_syrian",
        "egyptian",
        "gulf_emirati",
        "saudi",
        "moroccan",
        "arabizi_algerian",
        "eng",
    ]
    fits = [
        "msa",
        "msa_large",
        "levantine",
        "syrian",
        "egyptian",
        "moroccan",
        "mix_ar",
        "mix_ar_en",
        "eng",
    ]
    budgets = sorted(m["budget"].unique())
    stem = run_dir.name
    budget_curves(
        m,
        fig_dir / f"{stem}_budget_curves",
        f"Token reduction from continued BPE merges ({base} base, dev)",
        ["msa_large", "levantine", "mix_ar"],
        [
            ("dialect-ext", "msa"),
            ("levantine-native", "syrian_native"),
            ("dialect-ext", "gulf_emirati"),
            ("dialect-ext", "eng"),
        ],
    )
    parts = [
        "## Vocabulary ceiling: what a budget of new tokens can save (tokenizer-only)",
        _header(run_dir),
        "Reduction is `1 - tokens(extended) / tokens(base)` on dev text, with cluster-bootstrap "
        "intervals in `summary.csv`. No model is involved in any number in this section. "
        f"Round-trip failures across all conditions: {int(diag['roundtrip_failures'].sum())}.",
        f"![budget curves](figures/{stem}_budget_curves.png)",
    ]
    for budget in (1024, 8192, max(budgets)):
        if budget not in budgets:
            continue
        mb = m[m["budget"] == budget]
        a = _pct(mb[mb["corpus"] == "levantine-native"], "fit", "variety", native, fits)
        b = _pct(mb[mb["corpus"] == "dialect-ext"], "fit", "variety", translated, fits)
        parts += [
            f"### Continued BPE merges, {budget:,} added tokens, {base}: rows are the fitting text",
            "Natively written Levantine dev text (%):",
            to_markdown(a, ".1f"),
            "Translated dev text (Dialectal-Arabic-MMLU), Algerian Arabizi and English (%):",
            to_markdown(b, ".1f"),
        ]
    other = s[(s["base"] == base) & (s["budget"] == 8192) & (s["method"] != "merge_ext")]
    cols = pd.concat(
        [
            other[other["corpus"] == "levantine-native"].pivot_table(
                index=["method", "fit"], columns="variety", values="reduction"
            )[["syrian_native"]],
            other[other["corpus"] == "dialect-ext"].pivot_table(
                index=["method", "fit"], columns="variety", values="reduction"
            )[["msa", "levantine_syrian", "eng"]],
        ],
        axis=1,
    )
    parts += [
        f"### Other methods at 8,192 ({base}; for `route_bpe` the budget is the reused-id count) (%)",
        to_markdown((100 * cols).reset_index(), ".1f"),
    ]
    bases = s[
        (s["method"] == "merge_ext")
        & s["fit"].isin(["msa_large", "levantine", "mix_ar"])
        & s["budget"].isin([1024, 8192])
    ]
    nat = bases[
        (bases["corpus"] == "levantine-native") & (bases["variety"] == "syrian_native")
    ].assign(eval="syrian_native")
    msa = bases[(bases["corpus"] == "dialect-ext") & (bases["variety"] == "msa")].assign(eval="msa")
    cross = 100 * pd.concat([nat, msa]).pivot_table(
        index=["eval", "fit", "budget"], columns="base", values="reduction"
    )
    parts += ["### Across base tokenizers (%)", to_markdown(cross.reset_index(), ".1f")]
    util = s[
        (s["base"] == base)
        & (s["corpus"] == "dialect-ext")
        & (s["variety"] == "msa")
        & s["fit"].isin(["mix_ar", "msa_large"])
    ]
    util = util.assign(types_used_share=util["types_used_all_dev"] / util["budget"])[
        ["method", "fit", "budget", "types_used_share", "new_token_share_all_dev"]
    ]
    parts += ["### Vocabulary utilisation on all dev text", to_markdown(util, ".3f")]
    return "\n\n".join(parts)


def parity_section(run_dir: Path, base: str = "qwen2.5") -> str:
    s = pd.read_csv(run_dir / "summary.csv")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    native = {
        "wiki-native": ["msa_native", "egyptian_native", "moroccan_native"],
        "levantine-native": ["syrian_native"],
    }
    keep = pd.concat([s[(s["corpus"] == c) & s["variety"].isin(v)] for c, v in native.items()])
    keep = keep[keep["base"] == base]
    rows = []
    for (method, fit, budget), df in keep.groupby(["method", "fit", "budget"]):
        r = df.set_index("variety")["reduction"] * 100
        rows.append(
            {
                "method": method,
                "fit": fit,
                "budget": budget,
                **r.round(1).to_dict(),
                "min": r.min(),
                "mean": r.mean(),
            }
        )
    table = pd.DataFrame(rows)
    table = table[table["budget"].isin([1024, 8192])].sort_values(["budget", "fit", "method"])
    served = [
        {"artifact": Path(t["artifact"]).name, **t["merges_served"]}
        for t in run["trained"]
        if "merges_served" in t and base in t["artifact"]
    ]
    return "\n\n".join(
        [
            "## Allocation of the budget across varieties (tokenizer-only)",
            _header(run_dir),
            "All four evaluation sets here are natively written dev text reserved from the fitting "
            "sources. `min` and `mean` are over those four varieties.",
            to_markdown(table, ".1f"),
            "Merges chosen on behalf of each variety (parity runs):",
            to_markdown(pd.DataFrame(served)),
        ]
    )


def arabic_specific_section(run_dirs: list[Path], reference: str = "qwen3") -> str:
    parts = ["## Existing Arabic-specific tokenizers", _header(run_dirs[0])]
    for d in run_dirs:
        s = pd.read_csv(d / "summary.csv")
        wide = s.pivot_table(index="tokenizer", columns="variety", values="tokens_total")
        change = 100 * (1 - wide.div(wide.loc[reference], axis=1))
        meta = pd.read_csv(d / "tokenizers.csv").set_index("name")["vocab_size"]
        change.insert(0, "vocab_size", meta)
        parts += [
            f"Token reduction relative to `{reference}` on `{d.name}` (%; negative = more tokens):",
            to_markdown(change.reset_index(), ".1f"),
        ]
    return "\n\n".join(parts)


def input_only_section(run_dirs: list[Path]) -> str:
    parts = ["## Input-only super-tokens with self-distilled embeddings (small frozen-model pilot)"]
    for d in run_dirs:
        if not (d / "run.json").exists():
            continue
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        s = pd.read_csv(d / "summary.csv")
        s = s[
            [
                "variety",
                "condition",
                "n_items",
                "prompt_token_reduction",
                "raw_bits_per_target_token",
                "delta_bits_per_target_token",
                "nll_ratio",
                "nll_ratio_low",
                "nll_ratio_high",
            ]
        ]
        parts += [
            _header(d),
            f"Budget {run['config']['budget']:,}; {run['trained_parameters']:,} trained parameters; "
            f"{run['config']['train_steps']} steps in {run['train_seconds']:.0f} s; peak GPU memory "
            f"{run['peak_gpu_memory_mb']:.0f} MiB. Pre-stated criteria: {run['go_no_go']}",
            to_markdown(s, ".3f"),
        ]
    return "\n\n".join(parts)


def transfer_section(run_dir: Path, base: str = "qwen2.5") -> str:
    s = pd.read_csv(run_dir / "summary.csv")
    t = 100 * s[s["base"] == base].pivot_table(
        index=["budget", "fit", "method"], columns="variety", values="reduction"
    )
    return "\n\n".join(
        [
            "## Transfer check on independent native text (tokenizer-only)",
            _header(run_dir),
            "Evaluation text comes from sources that contributed nothing to the fitting text: "
            "Egyptian subtitles, novels and lyrics (ArzEn-MultiGenre) and dialect tweets (QCRI). "
            f"Token reduction (%), {base} base; rows are the fitting text.",
            to_markdown(t.reset_index(), ".1f"),
        ]
    )
