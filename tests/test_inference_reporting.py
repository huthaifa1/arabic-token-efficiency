import numpy as np
import pandas as pd
import pytest

from arabic_token_efficiency.config import InferenceConfig, ModelSpec
from arabic_token_efficiency.inference import cost
from arabic_token_efficiency.inference.benchmark import build_prompts
from arabic_token_efficiency.inference.energy import integrate
from arabic_token_efficiency.reporting.tables import parity_matrix, to_markdown, with_ci


def inference_config(**overrides):
    base = {
        "experiment": "e",
        "kind": "exploratory",
        "hypothesis": "h",
        "baseline": "b",
        "corpus_manifest": "m.json",
        "split": "dev",
        "varieties": ["eng", "msa"],
        "model": ModelSpec(name="m", source="a/b", revision="0" * 40, license="x"),
        "sentences_per_prompt": 2,
        "max_prompts": 3,
        "output_dir": "out",
    }
    return InferenceConfig(**(base | overrides))


def parallel_corpus(n=12):
    rows = []
    for i in range(n):
        for variety in ("eng", "msa"):
            rows.append(
                {
                    "parallel_id": f"c:dev:{i}",
                    "variety": variety,
                    "text": f"{variety}{i}",
                    "cluster": f"doc{i // 3}",
                }
            )
    return pd.DataFrame(rows)


def test_prompts_are_aligned_blocks_of_consecutive_sentences():
    prompts = build_prompts(parallel_corpus(), inference_config(), np.random.default_rng(0))
    assert len(prompts) == 6 and prompts["prompt_id"].nunique() == 3
    for _, block in prompts.groupby("prompt_id"):
        eng = block[block["variety"] == "eng"]["text"].iat[0].replace("eng", "").split()
        msa = block[block["variety"] == "msa"]["text"].iat[0].replace("msa", "").split()
        assert eng == msa and int(eng[1]) == int(eng[0]) + 1 and int(eng[0]) % 2 == 0


def test_prompt_selection_is_seeded_and_not_just_the_first_blocks():
    cfg = inference_config(max_prompts=2)
    a = build_prompts(parallel_corpus(40), cfg, np.random.default_rng(1))
    b = build_prompts(parallel_corpus(40), cfg, np.random.default_rng(1))
    assert a.equals(b)
    picks = {
        tuple(
            build_prompts(parallel_corpus(40), cfg, np.random.default_rng(s))["prompt_id"].unique()
        )
        for s in range(8)
    }
    assert len(picks) > 1


def test_single_sentence_prompts_carry_the_source_cluster():
    prompts = build_prompts(
        parallel_corpus(),
        inference_config(sentences_per_prompt=1, max_prompts=12),
        np.random.default_rng(0),
    )
    assert set(prompts["cluster"]) == {"doc0", "doc1", "doc2", "doc3"}


def test_exploratory_inference_cannot_read_heldout():
    with pytest.raises(ValueError, match="held-out"):
        inference_config(split="heldout")


def test_energy_integration_uses_the_trapezoid_rule():
    assert integrate([(0.0, 100.0), (1.0, 100.0), (3.0, 200.0)]) == pytest.approx(100 + 300)
    assert integrate([(0.0, 50.0)]) == 0


def test_cost_models():
    price = cost.ApiPrice(input_per_mtok=2.0, output_per_mtok=10.0)
    assert cost.estimated_api_cost(1_000_000, 100_000, price) == pytest.approx(3.0)
    assert cost.local_cost_per_task(36, 1.0) == pytest.approx(0.01)
    assert cost.local_cost_per_task(
        36, 1.0, adaptation_gpu_hours=10, amortization_tasks=1000
    ) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        cost.local_cost_per_task(36, 1.0, adaptation_gpu_hours=10)
    assert cost.break_even_tasks(
        10, baseline_gpu_seconds=3.0, adapted_gpu_seconds=2.0
    ) == pytest.approx(36000)
    assert cost.break_even_tasks(10, 2.0, 2.0) is None
    assert cost.quality_adjusted_cost(1.0, 0.5) == 2.0
    with pytest.raises(ValueError):
        cost.quality_adjusted_cost(1.0, 0.0)


def test_tables_render_and_order_by_mean_ratio():
    parity = pd.DataFrame(
        {
            "tokenizer": ["b", "b", "a", "a"],
            "variety": ["x", "y", "x", "y"],
            "token_ratio": [2.0, 2.2, 1.0, 1.2],
            "ci_low": [1.9, 2.1, 0.9, 1.1],
            "ci_high": [2.1, 2.3, 1.1, 1.3],
        }
    )
    matrix = parity_matrix(parity)
    assert list(matrix["tokenizer"]) == ["a", "b"]
    assert to_markdown(matrix, ".1f").splitlines()[2] == "| a | 1.0 | 1.2 |"
    assert with_ci(parity, "token_ratio").iat[0] == "2.00 [1.90, 2.10]"
    assert (
        with_ci(
            parity.assign(token_ratio=0.05, ci_low=0.01, ci_high=0.09),
            "token_ratio",
            1,
            percent=True,
        ).iat[0]
        == "5.0% [1.0, 9.0]"
    )
