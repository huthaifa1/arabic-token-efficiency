import unicodedata

import pytest

from arabic_token_efficiency.normalization import CONSERVATIVE, REGISTRY, Pipeline, conservative
from arabic_token_efficiency.normalization import chars as C

KITAB = C.cp(0x0643, 0x062A, 0x0627, 0x0628)
LAM_ALEF_LIGATURE = C.cp(0xFEFB)
SALAWAT = C.cp(0xFDFA)
ZWNJ, RLM = C.cp(0x200C), C.cp(0x200F)

SAMPLES = [
    KITAB,
    KITAB[0] + C.TATWEEL * 3 + KITAB[1:],
    KITAB[0] + C.FATHA + KITAB[1] + C.SHADDA + C.KASRA + KITAB[2:],
    f"  {KITAB}\t{KITAB}   x  \n  y ",
    LAM_ALEF_LIGATURE + SALAWAT,
    C.ALEF_HAMZA_ABOVE + C.ALEF_MAQSURA + C.TAA_MARBUTA + C.WAW_HAMZA + C.YAA_HAMZA,
    C.ARABIC_INDIC_DIGITS + C.ARABIC_COMMA + C.ARABIC_QUESTION,
    "sooooo good 1000 www",
    f"a{ZWNJ}b{RLM}c",
    "",
]


def letters(text: str) -> str:
    """Base letters only: what a reader would identify as the spelling."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        ch for ch in decomposed if unicodedata.category(ch).startswith("L") and ch != C.TATWEEL
    )


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("text", SAMPLES)
def test_every_transform_is_idempotent(name, text):
    once = REGISTRY[name](text)
    assert REGISTRY[name](once) == once


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_ascii_text_without_repeats_is_untouched(name):
    text = "Plain English text, with punctuation: 12345?"
    assert REGISTRY[name](text) == text


@pytest.mark.parametrize("text", SAMPLES)
def test_conservative_profile_keeps_letters_and_marks(text):
    out = conservative()(text)
    assert letters(out) == letters(text)
    for mark in C.HARAKAT + C.SHADDA + C.DAGGER_ALEF:
        assert out.count(mark) == text.count(mark)


def test_conservative_profile_contains_no_medium_or_high_risk_transform():
    assert conservative().max_risk in ("none", "low")
    assert all(REGISTRY[t].risk in ("none", "low") for t in CONSERVATIVE)


def test_canonical_transforms_preserve_canonical_equivalence():
    for t in REGISTRY.values():
        if t.reversibility == "canonical":
            for text in SAMPLES:
                assert unicodedata.normalize("NFD", t(text)) == unicodedata.normalize("NFD", text)


def test_tatweel_removed_inside_word_only():
    stretched = KITAB[0] + C.TATWEEL * 3 + KITAB[1:]
    assert REGISTRY["strip_tatweel"](stretched) == KITAB
    assert REGISTRY["strip_tatweel"](C.TATWEEL + KITAB) == C.TATWEEL + KITAB


def test_tatweel_carrying_a_diacritic_is_kept():
    text = KITAB[0] + C.TATWEEL + C.DAGGER_ALEF + KITAB[1]
    assert REGISTRY["strip_tatweel"](text) == text


def test_presentation_forms_expand_letters_but_not_word_ligatures():
    out = REGISTRY["presentation_forms"](LAM_ALEF_LIGATURE + SALAWAT)
    assert out == C.cp(0x0644, 0x0627) + SALAWAT
    assert len(REGISTRY["presentation_word_ligatures"](SALAWAT)) > 1


def test_invisible_strip_keeps_zwnj():
    assert REGISTRY["strip_invisible"](f"a{ZWNJ}b{RLM}c") == f"a{ZWNJ}bc"


def test_whitespace_preserves_line_breaks():
    assert REGISTRY["whitespace"]("  a \t b  \n  c ") == "a b\nc"


def test_harakat_strip_keeps_shadda():
    text = KITAB[0] + C.FATHA + KITAB[1] + C.SHADDA + C.KASRA
    assert REGISTRY["strip_harakat"](text) == KITAB[0] + KITAB[1] + C.SHADDA


def test_combining_hamza_is_not_treated_as_a_vowel_mark():
    decomposed = C.ALEF + C.cp(0x0654)
    assert REGISTRY["strip_harakat"](decomposed) == decomposed
    assert REGISTRY["alef_variants"](decomposed) == C.ALEF


def test_elongation_collapses_arabic_letters_only():
    stretched = KITAB[0] + KITAB[1] * 5 + KITAB[2:]
    assert REGISTRY["collapse_elongation"](stretched) == KITAB[0] + KITAB[1] * 2 + KITAB[2:]
    for untouched in ("sooooo 1000", "Henry VIII and III", "fill ____ here", "www GGG"):
        assert REGISTRY["collapse_elongation"](untouched) == untouched


def test_digit_mapping_preserves_value():
    assert REGISTRY["arabic_indic_digits"](C.ARABIC_INDIC_DIGITS) == "0123456789"


def test_pipeline_records_only_transforms_that_changed_the_text():
    result = Pipeline(["nfc", "strip_tatweel", "whitespace"]).apply(
        KITAB[0] + C.TATWEEL + KITAB[1:]
    )
    assert result.applied == ("strip_tatweel",)
    assert not Pipeline(["nfc"]).apply(KITAB).changed


def test_unknown_transform_is_rejected():
    with pytest.raises(KeyError):
        Pipeline(["does_not_exist"])
