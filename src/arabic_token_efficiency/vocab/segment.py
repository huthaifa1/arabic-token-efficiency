"""Script spans and a heuristic Arabic clitic segmenter.

The clitic segmenter is a small rule set, not a morphological analyser. It
strips at most one conjunction, one preposition, the definite article and one
pronominal suffix when the remaining stem keeps at least three letters. It
will wrongly split words whose root begins with a clitic letter, and it knows
nothing about dialect-specific clitics. It exists to test whether forbidding
merges across plausible morpheme boundaries changes the token-count ceiling.
"""

from __future__ import annotations

import re

from ..normalization import chars as C

_AR_CLASS = C.span(0x0621, 0x064A) + C.span(0x064B, 0x0655) + C.span(0x066E, 0x06D3) + C.DAGGER_ALEF
_ARABIC_WORD = re.compile(f"[{_AR_CLASS}]+")
_ARABIC_RUN = re.compile(f" ?[{_AR_CLASS}]+(?: [{_AR_CLASS}]+)*")

WAW, FAA, BAA, LAM, KAF = (C.cp(x) for x in (0x0648, 0x0641, 0x0628, 0x0644, 0x0643))
HAA, MEEM, NOON, YAA, ALEF = (C.cp(x) for x in (0x0647, 0x0645, 0x0646, 0x064A, 0x0627))
AL = ALEF + LAM

CONJUNCTIONS = (WAW, FAA)
PREPOSITIONS = (BAA, LAM, KAF)
SUFFIXES = tuple(
    sorted(
        (
            HAA + MEEM + ALEF,
            KAF + MEEM + ALEF,
            HAA + ALEF,
            HAA + MEEM,
            HAA + NOON,
            KAF + MEEM,
            KAF + NOON,
            NOON + ALEF,
            NOON + YAA,
            HAA,
            KAF,
            YAA,
        ),
        key=len,
        reverse=True,
    )
)
MIN_STEM = 3


def arabic_runs(text: str) -> list[tuple[int, int]]:
    """Maximal spans of Arabic-script words joined by single spaces, with a leading space."""
    return [m.span() for m in _ARABIC_RUN.finditer(text)]


def clitic_boundaries(word: str) -> list[int]:
    """Character offsets inside `word` where the rules place a clitic boundary."""
    if not _ARABIC_WORD.fullmatch(word):
        return []
    cuts: list[int] = []
    start, end = 0, len(word)

    def stem_len() -> int:
        return end - start

    if word[start] in CONJUNCTIONS and stem_len() - 1 >= MIN_STEM:
        start += 1
        cuts.append(start)
    if word.startswith(LAM + LAM, start) and stem_len() - 2 >= MIN_STEM:
        start += 1
        cuts.append(start)
        start += 1
        cuts.append(start)
    else:
        if (
            word[start] in PREPOSITIONS
            and word.startswith(AL, start + 1)
            and stem_len() - 3 >= MIN_STEM
        ):
            start += 1
            cuts.append(start)
        if word.startswith(AL, start) and stem_len() - 2 >= MIN_STEM:
            start += 2
            cuts.append(start)
    for suffix in SUFFIXES:
        if word.endswith(suffix, start, end) and stem_len() - len(suffix) >= MIN_STEM:
            end -= len(suffix)
            cuts.append(end)
            break
    return sorted(set(cuts))


def word_boundaries(text: str) -> set[int]:
    """Clitic boundary offsets for every Arabic word in a text."""
    out: set[int] = set()
    for m in _ARABIC_WORD.finditer(text):
        base = m.start()
        out.update(base + c for c in clitic_boundaries(m.group()))
    return out
