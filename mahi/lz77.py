"""Choosing LZ77 copies (encoder only).

A copy says "repeat the ``length`` residuals from ``distance`` back". Candidates are
maximal repeats at the short two-dimensional distances that have their own codes,
plus the latest earlier occurrence of each stretch of 4 to 64 residuals.

For given prices the cheapest combination is found directly. The cost of coding a
prefix hardly ever falls as the prefix grows (only the minimum length can make it),
so a repeat is best entered at its start, whatever its end.
What a repeat offers is therefore one number, valid until it ends, and a heap of
these numbers replaces the usual search over all starts and lengths.
"""

from __future__ import annotations

import heapq

import numpy as np

from .entropy import LZ77_WINDOW_SIZE, SPECIAL_DISTANCES

MIN_LENGTH = 3
_WINDOWS = (4, 8, 16, 32, 64)
_MIN_GAIN = 8.0          # bits a repeat must save before its own cost
_MAX_RUNS = 1_000_000    # memory guard, rarely reached


def distance_codes(multiplier: int) -> dict[int, int]:
    """Distances with a short code, for a stream whose widest channel is ``multiplier``."""
    out: dict[int, int] = {}
    if multiplier:
        for i, (dx, dy) in enumerate(SPECIAL_DISTANCES):
            out.setdefault(max(1, dx + multiplier * dy), i)
    return out


def distance_values(dist: np.ndarray, multiplier: int) -> np.ndarray:
    """Distances as the integers that are coded."""
    v = dist - 1 + (len(SPECIAL_DISTANCES) if multiplier else 0)
    for d, i in distance_codes(multiplier).items():
        v[dist == d] = i
    return v


def find_runs(val: np.ndarray, cost: np.ndarray, multiplier: int):
    """Maximal repeats worth considering: (start, end, distance) arrays."""
    n = len(val)
    P = np.concatenate(([0.0], np.cumsum(cost)))
    parts = []

    def keep(a, b, d):
        ok = (P[b] - P[a] > _MIN_GAIN) & (b - a >= MIN_LENGTH)
        if ok.any():
            parts.append((a[ok], b[ok], np.broadcast_to(d, a.shape)[ok]))

    for d in distance_codes(multiplier) or range(1, 9):
        if d >= n:
            continue
        differ = np.flatnonzero(val[d:] != val[:-d]) + d
        a = np.concatenate(([d], differ + 1))
        b = np.concatenate((differ, [n]))
        keep(a, b, d)
    h = val.astype(np.uint64) + np.uint64(1)
    size = 1
    factor = np.uint64(0x9E3779B97F4A7C15)
    for want in _WINDOWS:
        while size < want:  # hash of twice as many values, from two halves
            if len(h) <= size:
                return parts and tuple(np.concatenate(p) for p in zip(*parts))
            h = (h[:-size] * factor) ^ (h[:-size] >> np.uint64(29)) ^ (h[size:] * np.uint64(0xC2B2AE3D27D4EB4F))
            size *= 2
        at = np.flatnonzero(P[size:] - P[:-size] > _MIN_GAIN / 2)
        if len(at) < 2:
            continue
        order = at[np.argsort(h[at], kind="stable")]
        same = h[order[1:]] == h[order[:-1]]
        i, j = order[1:][same], order[:-1][same]
        ok = i - j <= LZ77_WINDOW_SIZE
        i, d = i[ok], (i - j)[ok]
        if not len(i):
            continue
        order = np.lexsort((i, d))
        i, d = i[order], d[order]
        # Positions close together at one distance belong to one repeat.
        new = np.concatenate(([True], (d[1:] != d[:-1]) | (i[1:] - i[:-1] > size)))
        first = np.flatnonzero(new)
        last = np.concatenate((first[1:], [len(i)])) - 1
        keep(i[first], i[last] + size, d[first])
    return parts and tuple(np.concatenate(p) for p in zip(*parts))


def choose(val: np.ndarray, cost: np.ndarray, multiplier: int, runs, copy_cost) -> tuple:
    """The best copies: (start, length, distance) arrays in order, not overlapping."""
    none = (np.zeros(0, np.int64),) * 3
    if not len(runs):
        return none
    a, b, d = runs
    P = np.concatenate(([0.0], np.cumsum(cost)))
    price = copy_cost(b - a, distance_values(d, multiplier))
    gain = P[b] - P[a] - price
    ok = np.flatnonzero(gain > 0)
    if len(ok) > _MAX_RUNS:
        ok = ok[np.argsort(-gain[ok], kind="stable")[:_MAX_RUNS]]
    if not len(ok):
        return none
    a, b, d, price = a[ok], b[ok], d[ok], price[ok]
    # Of repeats with the same start, one that ends sooner must be cheaper to matter.
    order = np.lexsort((-b, price, a))
    reach = np.maximum.accumulate(a[order] * (len(val) + 1) + b[order])
    order = order[np.concatenate(([True], reach[1:] > reach[:-1]))]
    a, b, d, price = a[order], b[order], d[order], price[order]
    A, B, C = a.tolist(), b.tolist(), price.tolist()
    marks = np.unique(np.concatenate(([0], a, a + MIN_LENGTH, b)))
    PM = P[marks]
    marks, PM = marks.tolist(), PM.tolist()
    # best[k]: cost of the first marks[k] residuals. how[k]: the copy that ends
    # there, or -1 for literals since the mark before.
    best, how, where = [0.0], [-1], {0: 0}
    heap: list = []
    r, count = 0, len(A)
    for k in range(1, len(marks)):
        at = marks[k]
        where[at] = k
        while r < count and A[r] + MIN_LENGTH <= at:  # long enough from here on
            offer = best[where[A[r]]] + C[r]
            if not (heap and heap[0][1] >= B[r] and heap[0][0] <= offer):
                heapq.heappush(heap, (offer, B[r], r))
            r += 1
        while heap and heap[0][1] < at:
            heapq.heappop(heap)
        e, h = best[-1] + PM[k] - PM[k - 1], -1
        if heap and heap[0][0] < e:
            e, h = heap[0][0], heap[0][2]
        best.append(e)
        how.append(h)
    out = []
    k = len(marks) - 1
    D = d.tolist()
    while k > 0:
        h = how[k]
        if h < 0:
            k -= 1
            continue
        out.append((A[h], marks[k] - A[h], D[h]))
        k = where[A[h]]
    if not out:
        return none
    return tuple(np.array(c, dtype=np.int64) for c in zip(*reversed(out)))
