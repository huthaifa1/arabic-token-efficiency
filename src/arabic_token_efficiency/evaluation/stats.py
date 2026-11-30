"""Paired bootstrap confidence intervals, optionally resampling whole clusters."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int
    n_clusters: int | None = None

    def excludes(self, value: float) -> bool:
        return self.low > value or self.high < value


def stream(seed: int, *labels: object) -> np.random.Generator:
    """An independent, reproducible generator for one named comparison.

    Each interval draws from its own stream, so adding, removing or reordering
    other comparisons cannot change it.
    """
    key = zlib.crc32("\x1f".join(str(x) for x in labels).encode("utf-8"))
    return np.random.default_rng([seed, key])


def _cluster_sums(values: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    return np.bincount(inverse, weights=values)


def paired_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    clusters: np.ndarray | None = None,
) -> Interval:
    """CI for sum(numerator) / sum(denominator) over aligned pairs.

    Without `clusters` the pair is the resampling unit. With `clusters` (one
    label per pair, e.g. the source article) whole clusters are resampled, which
    is the appropriate unit when items from one document are not independent.
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    if num.shape != den.shape or num.ndim != 1:
        raise ValueError("numerator and denominator must be aligned 1-D arrays")
    n = len(num)
    if n == 0:
        raise ValueError("no pairs")
    estimate = float(num.sum() / den.sum())
    n_clusters = None
    if clusters is not None:
        if len(clusters) != n:
            raise ValueError("clusters must have one label per pair")
        num, den = _cluster_sums(num, clusters), _cluster_sums(den, clusters)
        n_clusters = len(num)
    m = len(num)
    idx = rng.integers(0, m, size=(n_resamples, m))
    ratios = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(ratios, [alpha, 1 - alpha])
    return Interval(estimate, float(low), float(high), n, n_clusters)


def paired_mean_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    clusters: np.ndarray | None = None,
) -> Interval:
    """CI for mean(a - b) over aligned pairs, optionally resampling clusters."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    if n == 0:
        raise ValueError("no pairs")
    estimate = float(diff.mean())
    alpha = (1 - confidence) / 2
    if clusters is None:
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = diff[idx].mean(axis=1)
        n_clusters = None
    else:
        if len(clusters) != n:
            raise ValueError("clusters must have one label per pair")
        sums = _cluster_sums(diff, clusters)
        sizes = _cluster_sums(np.ones(n), clusters)
        n_clusters = len(sums)
        idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
        means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return Interval(estimate, float(low), float(high), n, n_clusters)
