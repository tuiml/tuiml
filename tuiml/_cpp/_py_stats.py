"""Pure-Python / NumPy fallback implementations for ``tuiml._cpp_ext.stats``."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def pool_adjacent_violators(
    y: np.ndarray,
    w: np.ndarray,
    increasing: bool = True,
) -> np.ndarray:
    """In-place Pool-Adjacent-Violators Algorithm (PAVA) matching ``pava.cpp``."""
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    n = int(y_arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)

    seq_y = y_arr if increasing else y_arr[::-1]
    seq_w = w_arr if increasing else w_arr[::-1]

    values: list[float] = []
    weights: list[float] = []
    sizes: list[int] = []

    for i in range(n):
        v = float(seq_y[i])
        wt = float(seq_w[i])
        sz = 1
        while values and values[-1] > v:
            prev_v = values.pop()
            prev_w = weights.pop()
            prev_sz = sizes.pop()
            total = prev_w + wt
            v = (prev_w * prev_v + wt * v) / total
            wt = total
            sz += prev_sz
        values.append(v)
        weights.append(wt)
        sizes.append(sz)

    out = np.repeat(np.asarray(values, dtype=np.float64), sizes)
    return out if increasing else out[::-1].copy()


def isotonic_fit(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    increasing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stable-sort ``(x, y, w)`` by ``x`` and run PAVA."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    order = np.argsort(x_arr, kind="mergesort")
    xs = x_arr[order]
    fitted = pool_adjacent_violators(y_arr[order], w_arr[order], increasing)
    return xs, fitted


def tail_probabilities(
    X_train: np.ndarray,
    X_query: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical left and right tail probabilities floored at ``1 / n_train``."""
    train = np.asarray(X_train, dtype=np.float64)
    query = np.asarray(X_query, dtype=np.float64)
    n_train, n_dim = train.shape
    n_query = query.shape[0]

    left = np.empty((n_query, n_dim), dtype=np.float64)
    right = np.empty((n_query, n_dim), dtype=np.float64)
    if n_train == 0 or n_dim == 0:
        return left, right

    floor_prob = 1.0 / float(n_train)
    sorted_train = np.sort(train, axis=0)
    for j in range(n_dim):
        col = sorted_train[:, j]
        q = query[:, j]
        n_le = np.searchsorted(col, q, side="right").astype(np.float64)
        n_lt = np.searchsorted(col, q, side="left").astype(np.float64)
        n_ge = float(n_train) - n_lt
        left[:, j] = np.maximum(n_le / n_train, floor_prob)
        right[:, j] = np.maximum(n_ge / n_train, floor_prob)
    return left, right


def skewness(X: np.ndarray) -> np.ndarray:
    """Adjusted Fisher-Pearson sample skewness per column."""
    arr = np.asarray(X, dtype=np.float64)
    n, n_dim = arr.shape
    res = np.zeros(n_dim, dtype=np.float64)
    if n < 3:
        return res
    mean = arr.mean(axis=0)
    diff = arr - mean
    m2 = np.mean(diff ** 2, axis=0)
    m3 = np.mean(diff ** 3, axis=0)
    valid = m2 > 0.0
    g1 = np.zeros(n_dim, dtype=np.float64)
    g1[valid] = m3[valid] / np.power(m2[valid], 1.5)
    res[valid] = g1[valid] * np.sqrt(float(n * (n - 1))) / float(n - 2)
    return res


def _counts_to_density(counts: np.ndarray, edges: np.ndarray, n_samples: int) -> np.ndarray:
    widths = np.diff(edges)
    out = np.zeros_like(counts, dtype=np.float64)
    valid = widths > 0.0
    out[valid] = counts[valid] / (float(n_samples) * widths[valid])
    return out


def equal_width_histogram(X: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-feature equal-width histogram edges and densities."""
    arr = np.asarray(X, dtype=np.float64)
    n, n_dim = arr.shape
    edges = np.empty((n_dim, n_bins + 1), dtype=np.float64)
    density = np.empty((n_dim, n_bins), dtype=np.float64)

    for j in range(n_dim):
        col = arr[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi <= lo:
            hi = lo + 1.0
        width = (hi - lo) / n_bins
        local_edges = lo + np.arange(n_bins + 1, dtype=np.float64) * width
        local_edges[-1] = hi
        bins = np.clip(((col - lo) / width).astype(int), 0, n_bins - 1)
        counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
        edges[j] = local_edges
        density[j] = _counts_to_density(counts, local_edges, n)
    return edges, density


def equal_frequency_histogram(X: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-feature equal-frequency (quantile) histogram edges and densities."""
    arr = np.asarray(X, dtype=np.float64)
    n, n_dim = arr.shape
    edges = np.empty((n_dim, n_bins + 1), dtype=np.float64)
    density = np.empty((n_dim, n_bins), dtype=np.float64)

    for j in range(n_dim):
        col = np.sort(arr[:, j])
        idxs = np.minimum(n - 1, (np.arange(n_bins + 1, dtype=np.float64) * n / n_bins).astype(int))
        local_edges = col[idxs].copy()
        local_edges[-1] = col[-1]
        if local_edges[-1] <= local_edges[-2]:
            local_edges[-1] = local_edges[-2] + max(1e-12, abs(float(local_edges[-2])) * 1e-9)
        bins = np.clip(np.searchsorted(local_edges, col, side="right") - 1, 0, n_bins - 1)
        counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
        edges[j] = local_edges
        density[j] = _counts_to_density(counts, local_edges, n)
    return edges, density


def histogram_density(
    edges: np.ndarray,
    density: np.ndarray,
    X_query: np.ndarray,
) -> np.ndarray:
    """Evaluate per-feature histogram densities on ``X_query``."""
    edges_arr = np.asarray(edges, dtype=np.float64)
    dens_arr = np.asarray(density, dtype=np.float64)
    query = np.asarray(X_query, dtype=np.float64)
    n_query, n_dim = query.shape
    n_bins = dens_arr.shape[1]
    result = np.empty((n_query, n_dim), dtype=np.float64)

    for j in range(n_dim):
        bins = np.clip(
            np.searchsorted(edges_arr[j], query[:, j], side="right") - 1,
            0,
            n_bins - 1,
        )
        result[:, j] = dens_arr[j, bins]
    return result
