"""Per-text selection among variety-specific merge tables (exploratory, tokenizer-only).

Question: with a fixed total number of new embedding rows, is it better to spend them on one
pooled table, or on one small table per variety and encode each text with whichever table
makes it shortest? No dialect classifier is involved: the shortest encoding is the selector.

    python experiments/vocabulary_adaptation/table_selection.py

Reads the merge tables written by `ate vocab-ceiling --config configs/vocab/parity_dev_v1.yaml`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from arabic_token_efficiency.config import TokenizerSpec
from arabic_token_efficiency.datasets import load_corpus
from arabic_token_efficiency.evaluation.stats import paired_ratio_ci, stream
from arabic_token_efficiency.utils import git_revision, utc_now, write_json
from arabic_token_efficiency.vocab import bpe, study

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/vocab/parity_dev_v1.yaml"
OUT = ROOT / "reports/vocabulary_adaptation/table_selection_dev_v1"
VARIETIES = {
    "msa": "msa_native",
    "egyptian": "egyptian_native",
    "moroccan": "moroccan_native",
    "levantine": "syrian_native",
}
PER_TABLE = [256, 512, 1024, 2048]
SEED = 20261129


def table(artifacts: Path, name: str) -> bpe.MergeTable:
    art = json.loads((artifacts / name).read_text(encoding="utf-8"))
    return bpe.MergeTable([tuple(m) for m in art["merges"]], art["first_new_id"])


def main() -> None:
    code = git_revision()
    cfg = study.load_config(CONFIG)
    artifacts = ROOT / cfg.artifact_dir
    frames = []
    for m in cfg.eval_manifests:
        df = load_corpus(ROOT / m, ROOT)
        frames.append(df[(df["split"] == "dev") & df["variety"].isin(VARIETIES.values())])
    corpus = pd.concat(frames, ignore_index=True)
    rows = []
    for spec in cfg.bases:
        tok = study._raw_tokenizer(TokenizerSpec.model_validate(spec.model_dump()))
        ids = [e.ids for e in tok.encode_batch(list(corpus["text"]), add_special_tokens=False)]
        base_len = np.array([len(x) for x in ids])
        own = {fit: table(artifacts, f"merge_ext__{fit}__{spec.name}.json") for fit in VARIETIES}
        pooled = table(artifacts, f"merge_ext__mix_4m__{spec.name}.json")
        for b in PER_TABLE:
            per_table = {fit: np.array([len(t.apply(x, b)) for x in ids]) for fit, t in own.items()}
            stacked = np.vstack([per_table[f] for f in VARIETIES])
            selected = stacked.min(axis=0)
            choice = np.array(list(VARIETIES))[stacked.argmin(axis=0)]
            conditions = {
                "selected_among_4_tables": selected,
                "pooled_same_total_rows": np.array([len(pooled.apply(x, 4 * b)) for x in ids]),
                "pooled_same_rows_per_text": np.array([len(pooled.apply(x, b)) for x in ids]),
            }
            for fit, variety in VARIETIES.items():
                idx = np.flatnonzero((corpus["variety"] == variety).to_numpy())
                conditions_v = conditions | {"own_variety_table": per_table[fit]}
                for name, lengths in conditions_v.items():
                    ci = paired_ratio_ci(
                        lengths[idx],
                        base_len[idx],
                        stream(SEED, "table_selection", spec.name, b, variety, name),
                        1000,
                    )
                    rows.append(
                        {
                            "base": spec.name,
                            "rows_per_table": b,
                            "total_rows": 4 * b,
                            "variety": variety,
                            "condition": name,
                            "reduction": 1 - ci.estimate,
                            "ci_low": 1 - ci.high,
                            "ci_high": 1 - ci.low,
                            "n": ci.n,
                            "own_table_chosen": float((choice[idx] == fit).mean())
                            if name.startswith("selected")
                            else np.nan,
                        }
                    )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    write_json(
        OUT / "run.json",
        {
            "experiment": "vocab-table-selection-dev-v1",
            "kind": "exploratory",
            "hypothesis": "With the same total number of new rows, choosing per text among four "
            "variety-specific tables by shortest encoding reduces tokens more than one pooled "
            "table on every natively written dev set. Falsified if the pooled table at the same "
            "total is at least as good on two or more of the four varieties.",
            "baseline": "Pooled continued-BPE table with the same total number of rows "
            "(4 x rows per table).",
            "created_utc": utc_now(),
            "code": code,
            "seed": SEED,
            "source_config": str(CONFIG.relative_to(ROOT)),
            "n_samples": int(len(corpus)),
            "artifacts": ["summary.csv", "run.json"],
        },
    )
    s = pd.DataFrame(rows)
    q = s[s["base"] == "qwen2.5"]
    print(
        (
            100
            * q.pivot_table(
                index=["total_rows", "condition"], columns="variety", values="reduction"
            )
        )
        .round(1)
        .to_string()
    )
    print(
        q[q["condition"].str.startswith("selected")]
        .pivot_table(index="total_rows", columns="variety", values="own_table_chosen")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
