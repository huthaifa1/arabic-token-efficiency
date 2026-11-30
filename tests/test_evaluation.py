import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from arabic_token_efficiency.config import BenchmarkConfig, TokenizerSpec, config_hash
from arabic_token_efficiency.evaluation.benchmark import count_tokens, parity_table
from arabic_token_efficiency.evaluation.metrics import aggregate, text_lengths
from arabic_token_efficiency.evaluation.normalization import change_statistics
from arabic_token_efficiency.evaluation.stats import paired_mean_diff_ci, paired_ratio_ci, stream
from arabic_token_efficiency.tokenizers.registry import LoadedTokenizer


class CharEncoder:
    """One token per character; id 0 for '?' so it can act as an unknown token."""

    def encode(self, text):
        return [0 if ch == "?" else 1 for ch in text]


def spec(name="chars", **kw):
    return TokenizerSpec(
        name=name, family="test", backend="tiktoken", source="none", license="n/a", **kw
    )


def char_tokenizer():
    return LoadedTokenizer(spec(), CharEncoder(), vocab_size=2, algorithm="char", unk_id=0)


def corpus():
    rows = []
    for i, (en, ar) in enumerate([("abcd", "abcdefgh"), ("ab", "abcd"), ("abc?", "abcdef")]):
        for variety, text in (("eng", en), ("msa", ar)):
            rows.append(
                {
                    "sample_id": f"{i}-{variety}",
                    "text": text,
                    "variety": variety,
                    "script": "Latn",
                    "source": "t",
                    "register": "r",
                    "split": "dev",
                    "parallel_id": f"p{i}",
                    "validated": True,
                    "cluster": f"doc{i // 2}",
                }
            )
    return pd.DataFrame(rows)


def test_text_lengths_count_words_characters_and_utf8_bytes():
    alef = chr(0x0627)
    out = text_lengths(pd.Series([f"{alef}{alef} ab"]))
    assert out.iloc[0].to_dict() == {"n_words": 2, "n_chars": 5, "n_bytes": 7}


def test_counts_aggregate_and_parity_match_hand_computation():
    per_sample = count_tokens(corpus(), char_tokenizer())
    assert per_sample["n_unk"].sum() == 1
    agg = aggregate(per_sample, ["tokenizer", "variety"]).set_index("variety")
    assert agg.loc["eng", "tokens_total"] == 10 and agg.loc["msa", "tokens_total"] == 18
    assert agg.loc["msa", "tokens_per_char"] == pytest.approx(1.0)
    parity = parity_table(per_sample, "eng", 0, 500, 0.95)
    row = parity.iloc[0]
    assert row["variety"] == "msa" and row["n_pairs"] == 3
    assert row["token_ratio"] == pytest.approx(1.8)
    assert row["ci_low"] <= 1.8 <= row["ci_high"]


def test_paired_ratio_ci_is_degenerate_for_constant_ratio_and_seeded():
    den = np.arange(1, 101, dtype=float)
    ci = paired_ratio_ci(2 * den, den, np.random.default_rng(1), 300)
    assert (ci.estimate, ci.low, ci.high) == pytest.approx((2.0, 2.0, 2.0))
    rng = np.random.default_rng(2)
    num = den * rng.uniform(1.0, 2.0, size=100)
    a = paired_ratio_ci(num, den, np.random.default_rng(3), 300)
    b = paired_ratio_ci(num, den, np.random.default_rng(3), 300)
    assert a == b and a.low < a.estimate < a.high and a.excludes(1.0)


def test_paired_mean_diff_ci_covers_zero_for_identical_inputs():
    x = np.arange(50, dtype=float)
    ci = paired_mean_diff_ci(x, x, np.random.default_rng(0), 200)
    assert ci.estimate == 0 and not ci.excludes(0.0)


def test_misaligned_pairs_are_rejected():
    with pytest.raises(ValueError):
        paired_ratio_ci(np.ones(3), np.ones(4), np.random.default_rng(0))


def test_change_statistics_report_merged_word_types():
    raw = pd.Series(["aa bb", "aab b", "cc"])
    out = change_statistics(raw, raw.str.replace("aab", "aa"))
    assert out["samples_changed"] == 1
    assert out["word_types_before"] == 5 and out["word_types_after"] == 4


def bench(**overrides):
    base = dict(
        experiment="e",
        kind="exploratory",
        hypothesis="h",
        baseline="b",
        corpus_manifest="m.json",
        split="dev",
        tokenizers=[spec()],
        output_dir="out",
    )
    return BenchmarkConfig(**(base | overrides))


def test_exploratory_experiment_cannot_read_heldout_split():
    with pytest.raises(ValidationError, match="held-out"):
        bench(split="heldout")
    assert bench(kind="confirmatory", split="heldout").split == "heldout"


def test_hub_tokenizers_must_pin_a_revision_and_names_are_unique():
    with pytest.raises(ValidationError, match="pin a revision"):
        TokenizerSpec(name="x", family="f", backend="hf", source="a/b", license="l")
    with pytest.raises(ValidationError, match="duplicate tokenizer names"):
        bench(tokenizers=[spec(), spec()])


def test_unknown_config_keys_are_rejected_and_hash_tracks_content():
    with pytest.raises(ValidationError):
        bench(typo_field=1)
    assert config_hash(bench()) == config_hash(bench())
    assert config_hash(bench()) != config_hash(bench(seed=1))


def test_cluster_bootstrap_is_wider_when_items_within_a_cluster_agree():
    rng = np.random.default_rng(0)
    cluster_effect = np.repeat(rng.normal(1.5, 0.3, size=40), 25)
    den = np.full(1000, 100.0)
    num = den * (cluster_effect + rng.normal(0, 0.02, size=1000))
    clusters = np.repeat(np.arange(40), 25)
    naive = paired_ratio_ci(num, den, np.random.default_rng(1), 1000)
    clustered = paired_ratio_ci(num, den, np.random.default_rng(1), 1000, clusters=clusters)
    assert clustered.estimate == naive.estimate and clustered.n_clusters == 40
    assert (clustered.high - clustered.low) > 3 * (naive.high - naive.low)


def test_cluster_bootstrap_with_singleton_clusters_matches_item_bootstrap_in_width():
    rng = np.random.default_rng(2)
    den = np.full(400, 50.0)
    num = den * rng.uniform(1.0, 2.0, size=400)
    naive = paired_ratio_ci(num, den, np.random.default_rng(3), 2000)
    single = paired_ratio_ci(num, den, np.random.default_rng(3), 2000, clusters=np.arange(400))
    assert (single.low, single.high) == pytest.approx((naive.low, naive.high))


def test_clustered_mean_difference_weights_clusters_by_size():
    a = np.array([1.0, 1.0, 1.0, 5.0])
    ci = paired_mean_diff_ci(
        a, np.zeros(4), np.random.default_rng(0), 500, clusters=np.array([0, 0, 0, 1])
    )
    assert ci.estimate == 2.0 and ci.low >= 1.0 and ci.high <= 5.0


def test_streams_are_reproducible_and_independent_of_other_comparisons():
    assert stream(1, "a", "b").integers(0, 10**9) == stream(1, "a", "b").integers(0, 10**9)
    assert stream(1, "a", "b").integers(0, 10**9) != stream(1, "a", "c").integers(0, 10**9)
    assert stream(1, "a").integers(0, 10**9) != stream(2, "a").integers(0, 10**9)


def test_parity_interval_does_not_depend_on_which_other_tokenizers_ran():
    one = count_tokens(corpus(), char_tokenizer())
    two = pd.concat([one, one.assign(tokenizer="aaa-first")])
    a = parity_table(one, "eng", 0, 300, 0.95)
    b = parity_table(two, "eng", 0, 300, 0.95)
    assert a.iloc[0].to_dict() == b[b["tokenizer"] == "chars"].iloc[0].to_dict()
