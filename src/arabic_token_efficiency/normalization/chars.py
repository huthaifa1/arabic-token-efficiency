"""Arabic-script code points used by the transforms.

Everything is built from numeric code points so that this source file contains
no invisible or combining characters and can be reviewed in any editor.
"""

from __future__ import annotations


def cp(*points: int) -> str:
    return "".join(chr(p) for p in points)


def span(first: int, last: int) -> str:
    """A regex character-class range, e.g. span(0x064B, 0x0652)."""
    return f"{chr(first)}-{chr(last)}"


TATWEEL = cp(0x0640)
FATHATAN, DAMMATAN, KASRATAN = cp(0x064B), cp(0x064C), cp(0x064D)
FATHA, DAMMA, KASRA = cp(0x064E), cp(0x064F), cp(0x0650)
SHADDA, SUKUN = cp(0x0651), cp(0x0652)
DAGGER_ALEF = cp(0x0670)

# Short vowels, tanween and sukun. Shadda is handled separately because it
# marks gemination rather than vocalisation.
HARAKAT = FATHATAN + DAMMATAN + KASRATAN + FATHA + DAMMA + KASRA + SUKUN

# Marks that may sit on a tatweel carrier: U+064B-U+0655 and dagger alef.
COMBINING_CLASS = span(0x064B, 0x0655) + DAGGER_ALEF

# Letters of the basic and extended Arabic blocks (no digits, no marks).
LETTER_CLASS = span(0x0621, 0x063A) + span(0x0641, 0x064A) + span(0x066E, 0x06D3)

ALEF = cp(0x0627)
ALEF_MADDA, ALEF_HAMZA_ABOVE, ALEF_HAMZA_BELOW, ALEF_WASLA = (
    cp(0x0622),
    cp(0x0623),
    cp(0x0625),
    cp(0x0671),
)
WAW, WAW_HAMZA = cp(0x0648), cp(0x0624)
YAA, YAA_HAMZA, ALEF_MAQSURA = cp(0x064A), cp(0x0626), cp(0x0649)
TAA_MARBUTA, HAA = cp(0x0629), cp(0x0647)

ARABIC_INDIC_DIGITS = cp(*range(0x0660, 0x066A))
ARABIC_COMMA, ARABIC_SEMICOLON, ARABIC_QUESTION, ARABIC_PERCENT = (
    cp(0x060C),
    cp(0x061B),
    cp(0x061F),
    cp(0x066A),
)

# Zero-width space, LRM/RLM, bidi embeddings and isolates, word joiner, BOM.
# ZWNJ (U+200C) and ZWJ (U+200D) are deliberately excluded: ZWNJ is
# orthographically meaningful in Persian and Kurdish, ZWJ is part of emoji
# sequences.
INVISIBLE_CLASS = (
    cp(0x200B, 0x200E, 0x200F)
    + span(0x202A, 0x202E)
    + cp(0x2060)
    + span(0x2066, 0x2069)
    + cp(0xFEFF)
)

# Positional glyph variants and letter ligatures. U+FE70-U+FE7F (spacing
# diacritic forms) and U+FDF0-U+FDFF (whole-word ligatures) are excluded.
PRESENTATION_CLASS = span(0xFB50, 0xFDEF) + span(0xFE80, 0xFEFC)
WORD_LIGATURE_CLASS = span(0xFDF0, 0xFDFF)

# Non-ASCII horizontal spaces plus tab.
UNICODE_SPACE_CLASS = cp(0x00A0, 0x1680) + span(0x2000, 0x200A) + cp(0x202F, 0x205F, 0x3000) + "\t"
