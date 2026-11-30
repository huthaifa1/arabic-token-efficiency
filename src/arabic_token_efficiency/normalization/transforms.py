"""Individually switchable Arabic text transformations.

Each transform is registered with an explicit *reversibility* class and a
*semantic risk* class. Those labels are claims made by this project, justified
in docs/METRICS.md and checked where possible by tests; they are not evidence
that a transform is safe for a given application.

Reversibility classes
    canonical   output is canonically equivalent Unicode (same abstract text)
    lossy       information is discarded and cannot be recovered from the output

Risk classes
    none    no reader-visible change
    low     typographic change only; letters and marks that carry meaning are kept
    medium  removes or merges information that sometimes disambiguates meaning
    high    merges distinct letters; routinely changes words, names or dialect spelling
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from . import chars as C

Reversibility = Literal["canonical", "lossy"]
Risk = Literal["none", "low", "medium", "high"]

_PRESENTATION = re.compile(f"[{C.PRESENTATION_CLASS}]")
_WORD_LIGATURE = re.compile(f"[{C.WORD_LIGATURE_CLASS}]")
_UNICODE_SPACES = re.compile(f"[{C.UNICODE_SPACE_CLASS}]")


@dataclass(frozen=True)
class Transform:
    name: str
    fn: Callable[[str], str]
    reversibility: Reversibility
    risk: Risk
    description: str
    cautions: str = ""

    def __call__(self, text: str) -> str:
        return self.fn(text)


REGISTRY: dict[str, Transform] = {}


def _decompose_glyph(match: re.Match[str]) -> str:
    glyph = match.group()
    base = unicodedata.normalize("NFKC", glyph)
    return glyph if " " in base else base


def register(
    name: str, reversibility: Reversibility, risk: Risk, description: str, cautions: str = ""
) -> Callable[[Callable[[str], str]], Callable[[str], str]]:
    def deco(fn: Callable[[str], str]) -> Callable[[str], str]:
        if name in REGISTRY:
            raise ValueError(f"duplicate transform: {name}")
        REGISTRY[name] = Transform(name, fn, reversibility, risk, description, cautions)
        return fn

    return deco


@register(
    "nfc",
    "canonical",
    "none",
    "Unicode canonical composition (NFC).",
    "Reorders combining marks into canonical order; byte-level identity is lost.",
)
def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@register(
    "presentation_forms",
    "lossy",
    "low",
    "Map Arabic presentation-form glyphs (U+FB50-FDEF, U+FE80-FEFC) to base letters.",
    "Whole-word ligatures U+FDF0-FDFF and spacing diacritic forms are kept; see "
    "presentation_word_ligatures.",
)
def presentation_forms(text: str) -> str:
    return _PRESENTATION.sub(_decompose_glyph, text)


@register(
    "presentation_word_ligatures",
    "lossy",
    "medium",
    "Expand whole-word ligatures (U+FDF0-FDFF) such as the salawat sign into words.",
    "Affects religious formulae; expansion usually increases length. Off by default.",
)
def presentation_word_ligatures(text: str) -> str:
    return _WORD_LIGATURE.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)


_TATWEEL_RUN = re.compile(
    f"(?<=[{C.LETTER_CLASS}{C.COMBINING_CLASS}]){C.TATWEEL}+(?![{C.COMBINING_CLASS}])"
)


@register(
    "strip_tatweel",
    "lossy",
    "low",
    "Remove tatweel (kashida, U+0640) used to stretch words.",
    "Kept when it carries a diacritic (e.g. dagger alef in Quranic orthography) or stands "
    "alone; elongation used for emphasis is lost.",
)
def strip_tatweel(text: str) -> str:
    return _TATWEEL_RUN.sub("", text)


_INVISIBLE = re.compile(f"[{C.INVISIBLE_CLASS}]")


@register(
    "strip_invisible",
    "lossy",
    "low",
    "Remove zero-width space, BOM, word joiner and bidi control characters.",
    "ZWNJ/ZWJ are kept. Bidi controls can affect rendering of mixed-direction text.",
)
def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)


_SPACE_RUN = re.compile(" {2,}")
_SPACE_AT_LINE_EDGE = re.compile(r" *\n *")


@register(
    "whitespace",
    "lossy",
    "low",
    "Map Unicode spaces and tabs to U+0020, collapse runs, trim line edges.",
    "Line breaks are preserved. Not appropriate for code, tables or poetry layout.",
)
def whitespace(text: str) -> str:
    text = _UNICODE_SPACES.sub(" ", text)
    text = _SPACE_RUN.sub(" ", text)
    text = _SPACE_AT_LINE_EDGE.sub("\n", text)
    return text.strip(" ")


_HARAKAT = re.compile(f"[{C.HARAKAT}]")


@register(
    "strip_harakat",
    "lossy",
    "medium",
    "Remove short-vowel marks, sukun and tanween (U+064B-0650, U+0652); keep shadda.",
    "Diacritics disambiguate homographs and are integral to Quranic, liturgical, "
    "pedagogical and poetic text and to some names. Never apply blindly.",
)
def strip_harakat(text: str) -> str:
    return _HARAKAT.sub("", text)


_SHADDA_DAGGER = re.compile(f"[{C.SHADDA}{C.DAGGER_ALEF}]")


@register(
    "strip_shadda_dagger",
    "lossy",
    "medium",
    "Remove shadda (gemination) and dagger alef.",
    "Shadda distinguishes verb forms (e.g. darasa / darrasa).",
)
def strip_shadda_dagger(text: str) -> str:
    return _SHADDA_DAGGER.sub("", text)


_ALEF = str.maketrans(
    dict.fromkeys((C.ALEF_MADDA, C.ALEF_HAMZA_ABOVE, C.ALEF_HAMZA_BELOW, C.ALEF_WASLA), C.ALEF)
)


@register(
    "alef_variants",
    "lossy",
    "medium",
    "Map hamzated/madda/wasla alef to bare alef.",
    "Merges distinct words (e.g. the particles an/in) and alters names.",
)
def alef_variants(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_ALEF)


@register(
    "alef_maqsura",
    "lossy",
    "high",
    "Map alef maqsura to yaa.",
    "Merges distinct words (preposition 'ala vs the name Ali). Egyptian convention writes "
    "final yaa undotted, so the mapping is not dialect-neutral.",
)
def alef_maqsura(text: str) -> str:
    return text.replace(C.ALEF_MAQSURA, C.YAA)


@register(
    "taa_marbuta",
    "lossy",
    "high",
    "Map taa marbuta to haa.",
    "Merges feminine nouns with possessive forms; changes pronunciation cues.",
)
def taa_marbuta(text: str) -> str:
    return text.replace(C.TAA_MARBUTA, C.HAA)


_HAMZA_CARRIER = str.maketrans({C.WAW_HAMZA: C.WAW, C.YAA_HAMZA: C.YAA})


@register(
    "hamza_carriers",
    "lossy",
    "high",
    "Map waw/yaa with hamza to plain waw/yaa.",
    "Changes spelling of common words and names.",
)
def hamza_carriers(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_HAMZA_CARRIER)


_DIGITS = str.maketrans(C.ARABIC_INDIC_DIGITS, "0123456789")


@register(
    "arabic_indic_digits",
    "lossy",
    "low",
    "Map Arabic-Indic digits (U+0660-0669) to ASCII digits.",
    "Numeric value is preserved; the script choice (a regional convention) is not. "
    "Decimal and thousands separators are left as written.",
)
def arabic_indic_digits(text: str) -> str:
    return text.translate(_DIGITS)


_PUNCT = str.maketrans(
    {
        C.ARABIC_COMMA: ",",
        C.ARABIC_SEMICOLON: ";",
        C.ARABIC_QUESTION: "?",
        C.ARABIC_PERCENT: "%",
    }
)


@register(
    "arabic_punctuation",
    "lossy",
    "low",
    "Map Arabic comma, semicolon, question mark and percent sign to ASCII.",
    "Changes typography readers expect in Arabic text; a model may echo the ASCII style.",
)
def arabic_punctuation(text: str) -> str:
    return text.translate(_PUNCT)


_ELONGATION = re.compile(f"([{C.LETTER_CLASS}])\\1{{2,}}")


@register(
    "collapse_elongation",
    "lossy",
    "medium",
    "Collapse an Arabic letter repeated three or more times to two.",
    "Expressive lengthening carries emphasis and sentiment. Latin letters, digits and "
    "underscores are left alone (Roman numerals, fill-in blanks, abbreviations).",
)
def collapse_elongation(text: str) -> str:
    return _ELONGATION.sub(r"\1\1", text)


def get(name: str) -> Transform:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown transform '{name}'; known: {sorted(REGISTRY)}") from None
