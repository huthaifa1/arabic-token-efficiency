"""Continued BPE merges chosen for parity across varieties.

Plain pooled BPE picks the pair that is most frequent in the pooled fitting text,
so the variety with the most repetitive or best-covered text wins the budget.
Here every variety keeps its own pair statistics, and each merge is chosen for
the variety that is currently worst off:

    c_v(M) = T_v(M) / T_v(0)          remaining share of variety v's tokens
    v*     = argmax_v c_v(M)          least-compressed variety so far
    merge  = most frequent pair in v*'s statistics

The chosen merge is then applied to every variety. This is the parity-aware BPE
objective (Foroutan et al.) applied to merges continued on top of an existing
tokenizer, with Arabic varieties as the groups. `mode="weighted"` instead picks
the pair with the largest sum of per-variety relative gains, which trades parity
for total compression.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Literal

Pair = tuple[int, int]


class BpeState:
    """Incremental pair statistics for one corpus of (symbol sequence, frequency) words."""

    def __init__(self, words: Iterable[tuple[Sequence[int], int]]):
        self.seqs: list[list[int]] = []
        self.freqs: list[int] = []
        for seq, freq in words:
            if len(seq) >= 2 and freq > 0:
                self.seqs.append(list(seq))
                self.freqs.append(freq)
        self.counts: dict[Pair, int] = defaultdict(int)
        self.where: dict[Pair, set[int]] = defaultdict(set)
        for i, seq in enumerate(self.seqs):
            f = self.freqs[i]
            for pair in zip(seq, seq[1:], strict=False):
                self.counts[pair] += f
                self.where[pair].add(i)
        self.heap = [(-c, pair) for pair, c in self.counts.items()]
        heapq.heapify(self.heap)
        self.initial_tokens = sum(len(s) * f for s, f in zip(self.seqs, self.freqs, strict=True))
        self.tokens = self.initial_tokens

    def best(self) -> tuple[Pair, int] | None:
        """Most frequent pair (ties to the smaller pair) without consuming it."""
        while self.heap:
            neg, pair = self.heap[0]
            current = self.counts.get(pair, 0)
            if current == -neg:
                return pair, current
            heapq.heappop(self.heap)
            if current > 0:
                heapq.heappush(self.heap, (-current, pair))
        return None

    def count(self, pair: Pair) -> int:
        return self.counts.get(pair, 0)

    def apply(self, pair: Pair, new_id: int) -> None:
        a, b = pair
        touched: set[Pair] = set()
        for i in list(self.where.get(pair, ())):
            seq, f = self.seqs[i], self.freqs[i]
            for old in zip(seq, seq[1:], strict=False):
                self.counts[old] -= f
                self.where[old].discard(i)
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
            self.tokens -= (len(seq) - len(merged)) * f
            self.seqs[i] = merged
            for new in zip(merged, merged[1:], strict=False):
                self.counts[new] += f
                self.where[new].add(i)
                touched.add(new)
        for p in touched:
            c = self.counts.get(p, 0)
            if c > 0:
                heapq.heappush(self.heap, (-c, p))
            else:
                self.counts.pop(p, None)
                self.where.pop(p, None)

    @property
    def remaining(self) -> float:
        return self.tokens / self.initial_tokens


def train_parity(
    corpora: dict[str, Iterable[tuple[Sequence[int], int]]],
    n_merges: int,
    first_new_id: int,
    mode: Literal["minimax", "weighted"] = "minimax",
    min_count: int = 2,
) -> tuple[list[Pair], list[str]]:
    """Learn merges across varieties. Returns the merges and, per merge, the variety it served."""
    states = {name: BpeState(words) for name, words in sorted(corpora.items())}
    merges: list[Pair] = []
    served: list[str] = []
    exhausted: set[str] = set()
    while len(merges) < n_merges and len(exhausted) < len(states):
        if mode == "minimax":
            name = max(
                (n for n in states if n not in exhausted), key=lambda n: (states[n].remaining, n)
            )
            top = states[name].best()
            if top is None or top[1] < min_count:
                exhausted.add(name)
                continue
            pair = top[0]
        else:
            candidates = {}
            for n, st in states.items():
                top = st.best()
                if top is not None and top[1] >= min_count:
                    candidates[top[0]] = n
            if not candidates:
                break
            pair, name = max(
                candidates.items(),
                key=lambda kv: (
                    sum(st.count(kv[0]) / st.initial_tokens for st in states.values()),
                    kv[0],
                ),
            )
        new_id = first_new_id + len(merges)
        merges.append(pair)
        served.append(name)
        for st in states.values():
            st.apply(pair, new_id)
    return merges, served
