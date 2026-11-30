"""Assemble figures and a Markdown results summary from benchmark output directories."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import plots
from .tables import to_markdown, with_ci

FLORES_ORDER = [
    "msa",
    "levantine_north",
    "levantine_south",
    "egyptian",
    "mesopotamian",
    "najdi",
    "taizzi_adeni",
    "tunisian",
    "moroccan",
    "msa_romanized",
]
EXT_ORDER = ["msa", "levantine_syrian", "egyptian", "gulf_emirati", "saudi", "moroccan"]


def _lossless(summary: pd.DataFrame) -> list[str]:
    worst = summary.groupby("tokenizer")["unk_rate"].max()
    return sorted(worst[worst == 0].index)


def tokenizer_section(run_dir: Path, fig_dir: Path, label: str, order: list[str]) -> str:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(run_dir / "summary.csv")
    parity = pd.read_csv(run_dir / "parity_vs_eng.csv")
    parity_msa = pd.read_csv(run_dir / "parity_vs_msa.csv")
    meta = pd.read_csv(run_dir / "tokenizers.csv")
    latency = pd.read_csv(run_dir / "latency.csv")
    lossless = _lossless(summary)
    lossy = sorted(set(summary["tokenizer"]) - set(lossless))

    stem = run_dir.name
    plots.parity_heatmap(
        parity[parity["tokenizer"].isin(lossless)],
        fig_dir / f"{stem}_parity_vs_eng",
        f"Tokens relative to parallel English ({label}, dev)",
        order,
    )
    dialect = parity_msa[
        parity_msa["tokenizer"].isin(lossless)
        & ~parity_msa["variety"].isin(["eng", "msa_romanized"])
    ]
    plots.parity_heatmap(
        dialect,
        fig_dir / f"{stem}_parity_vs_msa",
        f"Tokens relative to parallel MSA ({label}, dev)",
        order,
    )

    ratio = parity.assign(cell=with_ci(parity, "token_ratio")).pivot(
        index="tokenizer", columns="variety", values="cell"
    )
    ratio = ratio[[v for v in order if v in ratio.columns]]
    ratio = ratio.loc[parity.groupby("tokenizer")["token_ratio"].mean().sort_values().index]

    per_char = summary.pivot_table(index="tokenizer", columns="variety", values="tokens_per_char")
    per_word = summary.pivot_table(index="tokenizer", columns="variety", values="tokens_per_word")
    per_byte = summary.pivot_table(index="tokenizer", columns="variety", values="tokens_per_byte")
    info = meta[
        ["name", "family", "source", "revision", "vocab_size", "algorithm", "license"]
    ].copy()
    info["revision"] = info["revision"].fillna("").str[:8]
    lat = latency[["tokenizer", "us_per_text", "us_per_token", "mb_per_second"]]

    return "\n\n".join(
        [
            f"## Tokenizer baseline: {label}",
            f"Experiment `{run['experiment']}` ({run['kind']}), config hash `{run['config_hash']}`, "
            f"{run['n_samples']} samples, code commit `{run['code']['commit']}`"
            f"{' (dirty tree)' if run['code']['dirty'] else ''}.",
            f"Tokenizers that emitted unknown tokens on this corpus (lossy; excluded from figures): "
            f"{', '.join(lossy) or 'none'}.",
            "### Token ratio to parallel English, with 95% paired-bootstrap CI",
            to_markdown(ratio.reset_index()),
            f"![parity vs English](figures/{stem}_parity_vs_eng.png)",
            f"![parity vs MSA](figures/{stem}_parity_vs_msa.png)",
            "### Tokens per Unicode character",
            to_markdown(per_char.reset_index()),
            "### Tokens per whitespace word (fertility)",
            to_markdown(per_word.reset_index(), ".2f"),
            "### Tokens per UTF-8 byte",
            to_markdown(per_byte.reset_index()),
            "### Tokenizers",
            to_markdown(info),
            "### Tokenization latency (single thread, one text per call, median of repeats)",
            to_markdown(lat, ".2f"),
        ]
    )


def normalization_section(run_dir: Path, fig_dir: Path, label: str, varieties: list[str]) -> str:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    savings = pd.read_csv(run_dir / "token_savings.csv")
    changes = pd.read_csv(run_dir / "change_statistics.csv")
    stem = run_dir.name

    cons = savings[(savings["profile"] == "conservative") & savings["variety"].isin(varieties)]
    cons = cons.sort_values("variety", key=lambda col: col.map(varieties.index), kind="stable")
    plots.interval_dotplot(
        cons,
        fig_dir / f"{stem}_conservative",
        f"Token saving, conservative profile ({label}, dev)",
        "token saving (%)",
        "tokenizer",
        "token_saving",
        facet_col="variety",
        percent=True,
    )
    pooled = (
        savings[savings["variety"] != "eng"]
        .groupby(["profile", "max_risk", "tokenizer"])[["tokens_raw", "tokens_normalized"]]
        .sum()
    )
    pooled["saving_pct"] = 100 * (1 - pooled["tokens_normalized"] / pooled["tokens_raw"])
    by_profile = pooled["saving_pct"].unstack("tokenizer").reset_index()
    order = savings.drop_duplicates("profile")["profile"].tolist()
    by_profile = by_profile.set_index("profile").loc[order].reset_index()

    changed = (
        changes[changes["variety"] != "eng"]
        .groupby("profile")[["n_samples", "samples_changed"]]
        .sum()
    )
    changed["samples_changed_pct"] = 100 * changed["samples_changed"] / changed["n_samples"]
    merged = (
        changes[changes["variety"] != "eng"].groupby("profile")["word_types_merged_fraction"].mean()
    )
    changed["word_types_merged_pct_mean"] = 100 * merged
    changed = changed.loc[order].reset_index()[
        ["profile", "samples_changed_pct", "word_types_merged_pct_mean"]
    ]
    cons_table = cons.assign(saving=with_ci(cons, "token_saving", 2, percent=True)).pivot(
        index="tokenizer", columns="variety", values="saving"
    )[varieties]

    return "\n\n".join(
        [
            f"## Normalization: {label}",
            f"Experiment `{run['experiment']}` ({run['kind']}), config hash `{run['config_hash']}`, "
            f"{run['n_samples']} samples.",
            "Token saving is `1 - tokens(normalized) / tokens(raw)`; negative means the transform "
            "*increased* the token count. A saving says nothing about whether meaning survived.",
            "### Conservative profile, token saving with 95% paired-bootstrap CI",
            to_markdown(cons_table.reset_index()),
            f"![conservative savings](figures/{stem}_conservative.png)",
            "### Every profile: token saving (%) pooled over all non-English varieties",
            to_markdown(by_profile, ".2f"),
            "### How much text each profile touches (non-English varieties)",
            to_markdown(changed, ".2f"),
        ]
    )


def inference_section(run_dir: Path) -> str:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(run_dir / "summary.csv")
    rows = []
    for r in summary.to_dict("records"):
        row = {
            "variety": r["variety"],
            "prompt tokens (mean)": round(r["n_prompt_tokens_mean"], 1),
            "prefill ms (mean)": round(1000 * r["prefill_s_mean"], 2),
            "decode ms (mean)": round(1000 * r["decode_s_mean"], 1),
        }
        for metric, name in (
            ("n_prompt_tokens", "token ratio"),
            ("prefill_s", "prefill ratio"),
            ("end_to_end_s", "end-to-end ratio"),
        ):
            if pd.notna(r.get(f"{metric}_ratio")):
                row[name] = (
                    f"{r[f'{metric}_ratio']:.3f} [{r[f'{metric}_ratio_low']:.3f}, "
                    f"{r[f'{metric}_ratio_high']:.3f}]"
                )
            else:
                row[name] = "reference"
        rows.append(row)
    cfg, w, hw = run["config"], run["workload"], run["hardware"]
    energy = f"{w['energy_joules']:.0f} J" if w["energy_joules"] is not None else "not measurable"
    return "\n\n".join(
        [
            f"### `{run['experiment']}`",
            f"Model `{cfg['model']['source']}`@`{cfg['model']['revision'][:8]}` ({cfg['model']['dtype']}), "
            f"{cfg['sentences_per_prompt']} sentence(s) per prompt, {summary['n_prompts'].iat[0]} paired "
            f"prompts, {cfg['decode_tokens']} forced decode tokens, median of {cfg['repeats']} repeats, "
            f"batch size 1. Hardware: {hw.get('gpu', 'cpu')}, torch {hw.get('torch')}.",
            to_markdown(pd.DataFrame(rows)),
            f"Workload totals: {w['wall_seconds']:.0f} s wall, {w['gpu_hours']:.4f} GPU-hours, peak "
            f"allocated GPU memory {w['peak_gpu_memory_mb']:.0f} MiB, energy {energy} "
            f"({w['energy_note']}).",
        ]
    )
