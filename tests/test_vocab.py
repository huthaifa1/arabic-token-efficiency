import random

import numpy as np
import pytest

from arabic_token_efficiency.normalization import chars as C
from arabic_token_efficiency.vocab import bpe, segment
from arabic_token_efficiency.vocab.fitdata import FitSource, select
from arabic_token_efficiency.vocab.study import WordUnits, _segments

WAW, BAA, LAM, ALEF, KAF, TAA, HAA, MEEM, DAL, RAA, SEEN = (
    C.cp(x)
    for x in (
        0x0648,
        0x0628,
        0x0644,
        0x0627,
        0x0643,
        0x062A,
        0x0647,
        0x0645,
        0x062F,
        0x0631,
        0x0633,
    )
)
KITAB = KAF + TAA + ALEF + BAA


def naive_bpe(words, n_merges, first_new_id):
    seqs = [list(w) for w, _ in words]
    freqs = [f for _, f in words]
    merges = []
    for k in range(n_merges):
        counts = {}
        for seq, f in zip(seqs, freqs, strict=True):
            for pair in zip(seq, seq[1:], strict=False):
                counts[pair] = counts.get(pair, 0) + f
        if not counts:
            break
        pair, count = max(counts.items(), key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])))
        if count < 2:
            break
        merges.append(pair)
        for i, seq in enumerate(seqs):
            out, j = [], 0
            while j < len(seq):
                if j + 1 < len(seq) and (seq[j], seq[j + 1]) == pair:
                    out.append(first_new_id + k)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            seqs[i] = out
    return merges


@pytest.fixture(scope="module")
def random_words():
    rng = random.Random(7)
    return [
        (tuple(rng.choice([1, 2, 3, 4, 5]) for _ in range(rng.randint(1, 9))), rng.randint(1, 40))
        for _ in range(1500)
    ]


def test_trainer_matches_naive_reference(random_words):
    assert bpe.train(random_words, 60, 100) == naive_bpe(random_words, 60, 100)


def test_hand_computed_merges():
    merges = bpe.train([((1, 2, 3), 5), ((1, 2), 3), ((2, 3), 1)], 2, 10)
    assert merges == [(1, 2), (10, 3)]


def test_training_stops_below_min_count():
    assert bpe.train([((1, 2), 1), ((3, 4), 1)], 5, 10) == []


def test_apply_is_lossless_and_never_longer(random_words):
    table = bpe.MergeTable(bpe.train(random_words, 60, 100), 100)
    for seq, _ in random_words:
        for budget in (0, 7, 60):
            out = table.apply(seq, budget)
            assert table.expand(out) == list(seq)
            assert len(out) <= len(seq)
            assert all(x < 100 + budget for x in out)


def test_budgets_are_nested(random_words):
    """Applying a larger budget to the output of a smaller one equals applying it directly."""
    table = bpe.MergeTable(bpe.train(random_words, 60, 100), 100)
    for seq, _ in random_words[:300]:
        assert table.apply(table.apply(seq, 10), 60) == table.apply(seq, 60)


def test_more_budget_never_increases_total_length(random_words):
    table = bpe.MergeTable(bpe.train(random_words, 60, 100), 100)
    totals = [sum(len(table.apply(s, b)) * f for s, f in random_words) for b in (0, 5, 20, 60)]
    assert totals == sorted(totals, reverse=True) and totals[-1] < totals[0]


def test_constituents_expand_to_base_symbols():
    table = bpe.MergeTable([(1, 2), (10, 3)], 10)
    assert table.constituents(11) == [1, 2, 3]


def test_clitic_rules_strip_conjunction_article_and_suffix():
    word = WAW + ALEF + LAM + KITAB
    assert segment.clitic_boundaries(word) == [1, 3]
    assert segment.clitic_boundaries(KITAB + HAA + MEEM) == [4]
    assert segment.clitic_boundaries(BAA + ALEF + LAM + KITAB) == [1, 3]


def test_clitic_rules_keep_short_stems_and_non_arabic_words_whole():
    assert segment.clitic_boundaries(WAW + LAM + DAL) == []
    assert segment.clitic_boundaries("hello") == []
    assert segment.clitic_boundaries(KITAB + "x") == []


def test_arabic_runs_cover_only_arabic_words_and_inner_spaces():
    text = f"ok {KITAB} {KITAB}, x {KITAB}"
    runs = [text[a:b] for a, b in segment.arabic_runs(text)]
    assert runs == [f" {KITAB} {KITAB}", f" {KITAB}"]


def test_segments_split_only_at_cuts_between_tokens():
    ids, offsets = [5, 6, 7], [(0, 2), (2, 4), (4, 6)]
    assert _segments(ids, offsets, {2}) == [[5], [6, 7]]
    assert _segments(ids, offsets, {3}) == [[5, 6, 7]]


def test_word_units_replace_longest_match_and_round_trip():
    units = WordUnits([[1, 2], [1, 2, 3], [4, 5]], 100)
    ids = [1, 2, 3, 9, 4, 5, 1, 2]
    out = units.apply(ids, 3)
    assert out == [101, 9, 102, 100]
    assert units.expand(out) == ids
    assert units.apply(ids, 1) == [100, 3, 9, 4, 5, 100]


def test_fit_selection_drops_evaluation_sentences_and_respects_target():
    from arabic_token_efficiency.datasets.dedup import dedup_key

    held = "this exact sentence belongs to an evaluation corpus"
    docs = [f"document {i} has some ordinary text. {held}.\nsecond line {i}" for i in range(50)]
    source = FitSource(
        variety="x",
        kind="text_lines",
        license="CC0",
        provenance="test",
        authored="native",
        files=[],
        target_chars=300,
    )
    lines, stats = select(docs, source, np.random.default_rng(0), {dedup_key(held)})
    assert stats["lines_dropped_as_evaluation_text"] > 0
    assert all(held not in line for line in lines)
    assert 300 <= stats["chars"] < 400


def test_compress_reports_the_last_base_position_of_each_token():
    from arabic_token_efficiency.vocab.input_only import compress

    table = bpe.MergeTable([(1, 2), (10, 3)], 10)
    out, ends = compress(table, [1, 2, 3, 4, 1, 2], budget=2)
    assert out == [11, 4, 10]
    assert ends == [2, 3, 5]
    assert compress(table, [1, 2, 3], budget=0) == ([1, 2, 3], [0, 1, 2])
