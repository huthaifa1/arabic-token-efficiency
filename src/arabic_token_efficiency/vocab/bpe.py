"""Byte-pair-encoding merges learned over arbitrary integer sequences.

The same trainer serves two purposes:
  * continuing merges on top of an existing tokenizer (symbols are its token ids), and
  * a from-scratch character BPE (symbols are code points).

A merge creates a new symbol `first_new_id + rank`. Applying the first B merges
of a trained list is itself a valid BPE encoder, so one training run yields a
nested family of vocabularies for every budget up to its length.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Sequence

Pair = tuple[int, int]


def train(
    words: Iterable[tuple[Sequence[int], int]],
    n_merges: int,
    first_new_id: int,
    min_count: int = 2,
) -> list[Pair]:
    """Learn up to `n_merges` merges from (symbol sequence, frequency) pairs.

    Ties are broken by the smaller pair, so the result is deterministic.
    Training stops early when the best pair occurs fewer than `min_count` times.
    """
    seqs: list[list[int]] = []
    freqs: list[int] = []
    for seq, freq in words:
        if len(seq) >= 2 and freq > 0:
            seqs.append(list(seq))
            freqs.append(freq)

    counts: dict[Pair, int] = defaultdict(int)
    where: dict[Pair, set[int]] = defaultdict(set)
    for i, seq in enumerate(seqs):
        f = freqs[i]
        for pair in zip(seq, seq[1:], strict=False):
            counts[pair] += f
            where[pair].add(i)

    heap = [(-c, pair) for pair, c in counts.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []
    while heap and len(merges) < n_merges:
        neg, pair = heapq.heappop(heap)
        current = counts.get(pair, 0)
        if current != -neg:
            if current > 0:
                heapq.heappush(heap, (-current, pair))
            continue
        if current < min_count:
            break
        new_id = first_new_id + len(merges)
        merges.append(pair)
        a, b = pair
        touched: set[Pair] = set()
        for i in list(where[pair]):
            seq, f = seqs[i], freqs[i]
            for old in zip(seq, seq[1:], strict=False):
                counts[old] -= f
                where[old].discard(i)
                touched.add(old)
            merged: list[int] = []
            j = 0
            while j < len(seq):
                if j + 1 < len(seq) and seq[j] == a and seq[j + 1] == b:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(seq[j])
                    j += 1
            seqs[i] = merged
            for new in zip(merged, merged[1:], strict=False):
                counts[new] += f
                where[new].add(i)
                touched.add(new)
        for p in touched:
            c = counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)
    return merges


class MergeTable:
    """Applies the first `budget` merges of a trained list."""

    def __init__(self, merges: Sequence[Pair], first_new_id: int):
        self.merges = list(merges)
        self.first_new_id = first_new_id
        self.rank: dict[Pair, int] = {pair: r for r, pair in enumerate(self.merges)}

    def __len__(self) -> int:
        return len(self.merges)

    def apply(self, ids: Sequence[int], budget: int | None = None) -> list[int]:
        limit = len(self.merges) if budget is None else min(budget, len(self.merges))
        seq = list(ids)
        rank = self.rank
        while len(seq) >= 2:
            best = limit
            for pair in zip(seq, seq[1:], strict=False):
                r = rank.get(pair, limit)
                if r < best:
                    best = r
            if best >= limit:
                break
            a, b = self.merges[best]
            new_id = self.first_new_id + best
            out: list[int] = []
            j = 0
            n = len(seq)
            while j < n:
                if j + 1 < n and seq[j] == a and seq[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            seq = out
        return seq

    def expand(self, ids: Iterable[int]) -> list[int]:
        """Inverse of `apply`: replace every merged symbol by its original symbols."""
        out: list[int] = []
        stack = list(ids)[::-1]
        first = self.first_new_id
        while stack:
            x = stack.pop()
            if x >= first:
                a, b = self.merges[x - first]
                stack.append(b)
                stack.append(a)
            else:
                out.append(x)
        return out

    def constituents(self, new_id: int) -> list[int]:
        return self.expand([new_id])
