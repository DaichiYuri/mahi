"""Forward colour transforms, encoder side (enc_rct.cc, enc_palette.cc)."""

from __future__ import annotations

import numpy as np

from .encode import EncChannel, gradient_bits
from .transforms import PALETTE, RCT, Transform, _rct_permutation

# kind 0 only permutes, so one permutation of it is enough.
_RCT_TYPES = [0] + [7 * p + k for p in range(6) for k in range(1, 7)]


def forward_rct(planes: list[np.ndarray], rct_type: int) -> list[np.ndarray]:
    """Exact inverse of transforms.inverse_rct on three planes."""
    permutation, kind = divmod(rct_type, 7)
    a, b, c = (planes[i] for i in _rct_permutation(permutation))
    if kind == 6:  # YCoCg-R
        co = a - c
        tmp = c + (co >> 1)
        cg = b - tmp
        return [tmp + (cg >> 1), co, cg]
    second, third = kind >> 1, kind & 1
    if second == 1:
        b = b - a
    elif second == 2:
        b = b - ((a + c) >> 1)
    return [a, b, c - a if third else c]


def best_rct(planes: list[np.ndarray]) -> int:
    """The colour transform with the smallest estimated size, judged on a crop."""
    h, w = planes[0].shape
    y, x = max(0, (h - 256) // 2), max(0, (w - 256) // 2)
    crop = [p[y:y + 256, x:x + 256] for p in planes]
    cache: dict[bytes, float] = {}

    def bits(a):
        key = a.tobytes()
        if key not in cache:
            cache[key] = gradient_bits(a)
        return cache[key]

    return min(_RCT_TYPES, key=lambda t: sum(bits(p) for p in forward_rct(crop, t)))


def forward_palette(planes: list[np.ndarray], max_colors: int):
    """(transform, palette channel, index plane), or None if there are too many colours.

    Colours are sorted by their sum, a rough luminance, so that similar colours
    get nearby indices.
    """
    key = np.zeros(planes[0].shape, dtype=np.uint64)
    low = min(int(p.min()) for p in planes)  # negative after a smooth layer
    low = min(low, 0)
    for p in planes:
        key = (key << np.uint64(16)) | (p - low).astype(np.uint64)
    u, inverse = np.unique(key, return_inverse=True)
    if len(u) > max_colors:
        return None
    n = len(planes)
    colors = np.stack([(u >> np.uint64(16 * (n - 1 - i))) & np.uint64(0xFFFF) for i in range(n)]).astype(np.int64) + low
    order = np.lexsort((*colors[::-1], colors.sum(0)))
    rank = np.empty(len(u), dtype=np.int64)
    rank[order] = np.arange(len(u))
    t = Transform(PALETTE, begin_c=0, num_c=n, nb_colors=len(u))
    return t, EncChannel(colors[:, order], -1, -1), rank[inverse].reshape(key.shape)


def palette_orders(colors: np.ndarray, index: np.ndarray):
    """Other orders for the palette ``colors`` (channels, entries), as arrays of old positions.

    Which is best depends on the image: neighbouring numbers should look alike for
    prediction and occur side by side, and the palette itself should be cheap to store.
    """
    n = colors.shape[1]
    count = np.bincount(index.ravel(), minlength=n)
    yield "channels", np.lexsort(colors[::-1])
    yield "tour", _color_tour(colors.T, int(count.argmax()))
    yield "neighbours", _neighbour_order(index, n)


def _color_tour(colors: np.ndarray, start: int) -> np.ndarray:
    """Always go to the nearest colour that is left."""
    left = colors.astype(np.int64)
    at = np.arange(len(left))
    here = start
    order = []
    while True:
        order.append(at[here])
        color = left[here]
        left, at = np.delete(left, here, axis=0), np.delete(at, here)
        if not len(at):
            return np.array(order)
        here = int(np.abs(left - color).sum(1).argmin())


def _neighbour_order(index: np.ndarray, n: int) -> np.ndarray:
    """Colours that touch get nearby numbers (after Zeng, Li and Lei, 2000).

    Colours are added one by one, the one that touches the placed ones most, at
    the end of the row where its neighbours are.
    """
    touch = np.zeros((n, n), dtype=np.float32)
    for a, b in ((index[:, 1:], index[:, :-1]), (index[1:], index[:-1])):
        pairs, times = np.unique(a.ravel() * n + b.ravel(), return_counts=True)
        np.add.at(touch, (pairs // n, pairs % n), times)
    touch += touch.T
    np.fill_diagonal(touch, 0)
    row = np.empty(2 * n + 1, dtype=np.int64)
    lo = hi = n
    row[n] = touch.sum(1).argmax()
    score = touch[row[n]].copy()
    score[row[n]] = -1
    for _ in range(n - 1):
        new = int(score.argmax())
        m = hi - lo + 1
        lean = touch[new, row[lo:hi + 1]] @ (m - 1 - 2 * np.arange(m))
        if lean > 0:
            lo -= 1
            row[lo] = new
        else:
            hi += 1
            row[hi] = new
        score += touch[new]
        score[row[lo:hi + 1]] = -1
    return row[lo:hi + 1].copy()


def rct_transform(rct_type: int) -> Transform:
    return Transform(RCT, begin_c=0, rct_type=rct_type)
