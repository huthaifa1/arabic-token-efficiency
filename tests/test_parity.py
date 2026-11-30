import random

import pytest

from arabic_token_efficiency.vocab import bpe, parity


def corpus(rng, alphabet, n):
    return [
        (tuple(rng.choice(alphabet) for _ in range(rng.randint(2, 8))), rng.randint(1, 30))
        for _ in range(n)
    ]


@pytest.fixture(scope="module")
def two_varieties():
    rng = random.Random(1)
    return {"big": corpus(rng, [1, 2, 3, 4], 1500), "small": corpus(rng, [5, 6, 7, 8, 1], 300)}


def remaining(merges, words):
    table = bpe.MergeTable(merges, 100)
    return sum(len(table.apply(w)) * f for w, f in words) / sum(len(w) * f for w, f in words)


def test_single_variety_parity_equals_plain_bpe(two_varieties):
    merges, served = parity.train_parity({"big": two_varieties["big"]}, 40, 100)
    assert merges == bpe.train(two_varieties["big"], 40, 100)
    assert set(served) == {"big"}


def test_minimax_helps_the_variety_that_pooled_bpe_neglects(two_varieties):
    pooled = bpe.train(two_varieties["big"] + two_varieties["small"], 40, 100)
    minimax, served = parity.train_parity(two_varieties, 40, 100)
    worst_pooled = max(remaining(pooled, w) for w in two_varieties.values())
    worst_minimax = max(remaining(minimax, w) for w in two_varieties.values())
    assert worst_minimax < worst_pooled - 0.05
    assert served.count("small") > served.count("big")


def test_state_tracks_token_total_exactly(two_varieties):
    state = parity.BpeState(two_varieties["big"])
    merges = bpe.train(two_varieties["big"], 25, 100)
    for rank, pair in enumerate(merges):
        state.apply(pair, 100 + rank)
    assert state.remaining == pytest.approx(remaining(merges, two_varieties["big"]))


def test_weighted_mode_is_deterministic_and_respects_budget(two_varieties):
    a = parity.train_parity(two_varieties, 30, 100, mode="weighted")
    b = parity.train_parity(two_varieties, 30, 100, mode="weighted")
    assert a == b and len(a[0]) == 30


def test_training_stops_when_every_variety_is_exhausted():
    merges, _ = parity.train_parity({"a": [((1, 2), 1)], "b": [((3, 4), 1)]}, 10, 100)
    assert merges == []
