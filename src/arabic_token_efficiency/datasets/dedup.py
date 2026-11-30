"""Exact and near-duplicate detection used to keep dev and held-out sets apart."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence

_MARKS = "".join(chr(c) for c in (0x0640, *range(0x064B, 0x0653), 0x0670))
_STRIP = re.compile(rf"[\W_{_MARKS}]+", re.UNICODE)


def dedup_key(text: str) -> str:
    """Aggressive comparison key: casefolded letters and digits only.

    Used only to decide whether two samples are the same text; never stored as
    the sample text.
    """
    return _STRIP.sub("", unicodedata.normalize("NFKC", text).casefold())


def shingles(text: str, n: int = 5) -> frozenset[str]:
    key = dedup_key(text)
    if len(key) <= n:
        return frozenset({key}) if key else frozenset()
    return frozenset(key[i : i + n] for i in range(len(key) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(
    left: Sequence[str],
    right: Sequence[str],
    threshold: float,
    n: int = 5,
    containment: float | None = None,
    containment_min_shingles: int = 56,
) -> list[tuple[int, int, float]]:
    """Return (i, j, similarity) for left[i] ~ right[j] with Jaccard >= threshold.

    With `containment`, a pair also matches when that share of the shorter text's shingles
    occurs in the other text, provided the shorter text has at least
    `containment_min_shingles` shingles. This catches a passage quoted inside a longer item.

    Candidate pairs come from an inverted index over character n-gram shingles,
    so the cost is driven by shared shingles rather than all pairs.
    """
    right_sh = [shingles(t, n) for t in right]
    index: dict[str, list[int]] = defaultdict(list)
    for j, sh in enumerate(right_sh):
        for s in sh:
            index[s].append(j)
    pairs: list[tuple[int, int, float]] = []
    for i, text in enumerate(left):
        sh = shingles(text, n)
        if not sh:
            continue
        shared: dict[int, int] = defaultdict(int)
        for s in sh:
            for j in index.get(s, ()):
                shared[j] += 1
        for j, inter in shared.items():
            union = len(sh) + len(right_sh[j]) - inter
            sim = inter / union
            shorter = min(len(sh), len(right_sh[j]))
            contained = (
                containment is not None
                and shorter >= containment_min_shingles
                and inter / shorter >= containment
            )
            if sim >= threshold or contained:
                pairs.append((i, j, sim))
    return pairs


def exact_duplicate_mask(texts: Iterable[str]) -> list[bool]:
    """True for every occurrence after the first of the same dedup key."""
    seen: set[str] = set()
    mask = []
    for t in texts:
        k = dedup_key(t)
        mask.append(k in seen)
        seen.add(k)
    return mask


def bucket(text: str, n_buckets: int = 100) -> int:
    """Stable bucket of a text, used to reserve part of a source for evaluation.

    Texts with the same dedup key always land in the same bucket, so a line can
    never be on both sides of a fit/evaluation split.
    """
    digest = hashlib.sha256(dedup_key(text).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % n_buckets
