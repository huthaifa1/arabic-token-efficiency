"""End-to-end run of the documented offline demo: corpus build, benchmark, normalization."""

import json
import shutil

import pandas as pd
import pytest

from arabic_token_efficiency.config import (
    TokenizerSpec,
    load_benchmark_config,
    load_corpus_config,
)
from arabic_token_efficiency.datasets import build, load_corpus
from arabic_token_efficiency.evaluation import benchmark, normalization
from arabic_token_efficiency.tokenizers import load


@pytest.fixture(scope="module")
def workspace(root, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("demo")
    (tmp / "data/sample").mkdir(parents=True)
    shutil.copy(root / "data/sample/seed_samples.jsonl", tmp / "data/sample/seed_samples.jsonl")
    manifest = build(load_corpus_config(root / "configs/corpus/seed.yaml"), root=tmp)
    return tmp, manifest


def test_seed_corpus_builds_with_clusters_and_no_leakage(workspace):
    tmp, manifest = workspace
    df = load_corpus(tmp / manifest["manifest_path"], root=tmp)
    assert len(df) == 25 and df["cluster"].notna().all()
    assert not df["validated"].any()
    assert manifest["leakage_report"]["dev_samples_removed"] == 0


def test_offline_tokenizer_benchmark_end_to_end(root, workspace):
    tmp, _ = workspace
    cfg = load_benchmark_config(root / "configs/demo/tokenizers_offline.yaml")
    result = benchmark.run(cfg, root=tmp)
    out = tmp / cfg.output_dir
    for name in ("summary.csv", "parity_vs_eng.csv", "latency.csv", "tokenizers.csv", "run.json"):
        assert (out / name).exists()
    summary = pd.read_csv(out / "summary.csv")
    by_bytes = summary[summary["tokenizer"] == "utf8-bytes"]
    assert (by_bytes["tokens_per_byte"] == 1.0).all()
    per_char = by_bytes.groupby("variety")["tokens_per_char"].min()
    assert per_char["msa"] > per_char["eng"]
    by_chars = summary[summary["tokenizer"] == "characters"]
    assert (by_chars["tokens_per_char"] == 1.0).all()
    parity = result["parity"]
    assert {"token_ratio", "ci_low", "ci_high", "n_clusters"} <= set(parity.columns)
    assert (parity["ci_low"] <= parity["token_ratio"]).all()
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["kind"] == "exploratory" and record["n_samples"] == 18


def test_offline_normalization_end_to_end(root, workspace):
    tmp, _ = workspace
    cfg = load_benchmark_config(root / "configs/demo/normalization_offline.yaml")
    result = normalization.run(cfg, root=tmp)
    savings = result["savings"]
    chars = savings[savings["tokenizer"] == "characters"]
    stress = chars[(chars["source"] == "seed/authored-stress") & (chars["variety"] == "msa")]
    tatweel = stress[stress["profile"] == "strip_tatweel"]
    harakat = stress[stress["profile"] == "strip_harakat"]
    assert len(tatweel) == 1 and len(harakat) == 1
    assert (tatweel["token_saving"] > 0).all() and (harakat["token_saving"] > 0).all()
    english = chars[chars["variety"] == "eng"]
    assert (english["token_saving"] == 0).all()
    changes = result["changes"]
    assert (changes["samples_changed_fraction"] <= 1).all()


def test_builtin_tokenizers_and_unknown_name():
    def spec(source):
        return TokenizerSpec(
            name=source, family="builtin", backend="builtin", source=source, license="n/a"
        )

    assert load(spec("utf8-bytes")).count("ab") == 2
    assert load(spec("characters")).count(chr(0x0628) * 3) == 3
    assert load(spec("utf8-bytes")).count(chr(0x0628) * 3) == 6
    assert load(spec("whitespace")).count("one two  three") == 3
    with pytest.raises(ValueError, match="unknown builtin"):
        load(spec("nope"))
