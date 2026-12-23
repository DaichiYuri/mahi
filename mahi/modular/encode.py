"""Modular encoding: MA-tree learning and residual generation.

The encoder-side counterpart of :mod:`mahi.modular.decode`. libjxl's real
tree learner (enc_ma.cc) is big and heavily tuned; this one keeps the same
idea in a small form:

1. Collect a sample of pixels. For each one record a few properties and
   the residual every candidate predictor would leave.
2. Grow a tree greedily. At each node choose the predictor whose
   residuals cost the fewest bits, then try splitting on each candidate
   property at a few quantile thresholds. Keep the split if it saves
   enough bits to pay for the extra node and histogram.
3. Encode every pixel: walk the tree to a leaf, predict, and emit
   ``pack_signed(value - prediction)`` under the leaf's context.

The cost of a set of residuals is estimated from the hybrid-uint tokens
they produce: their entropy plus the raw extra bits.
"""

from __future__ import annotations

import math
from array import array

from ..entropy import HybridUintConfig
from ..fields import pack_signed
from .image import Channel
from .predict import (WeightedHeader, WeightedPredictor, neighbors, predict_one,
                      ZERO, LEFT, TOP, AVERAGE0, SELECT, GRADIENT, WEIGHTED, TOP_RIGHT)
from .tree import Node, bfs_order

# Per-effort settings: candidate predictors, candidate split properties,
# maximum tree depth below the per-channel split, and sample budget.
EFFORT_SETTINGS = {
    1: dict(predictors=[GRADIENT], props=[], depth=0, samples=0),
    2: dict(predictors=[GRADIENT, SELECT, LEFT, TOP, AVERAGE0, ZERO], props=[4, 5, 10, 11, 12],
            depth=3, samples=24000),
    3: dict(predictors=[GRADIENT, WEIGHTED, SELECT, LEFT, TOP, AVERAGE0, TOP_RIGHT, ZERO],
            props=[15, 4, 5, 9, 10, 11, 12, 13, 14], depth=5, samples=60000),
}

_UINT_CONFIG = HybridUintConfig(4, 1, 0)
SPLIT_COST_BITS = 60.0  # rough price of a node plus one more histogram


class Unit:
    """One channel inside one modular stream: what the decoder sees.

    ``channels`` is the stream's channel list (needed because properties
    are computed per stream), ``ci`` the channel index inside it and
    ``stream_id`` property 1.
    """

    __slots__ = ("channels", "ci", "stream_id", "kind")

    def __init__(self, channels: list[Channel], ci: int, stream_id: int, kind: tuple):
        self.channels = channels
        self.ci = ci
        self.stream_id = stream_id
        self.kind = kind  # (is_group_stream, ci): units sharing a subtree


# ---------------------------------------------------------------- features
def _pixel_props(W, N, NW, NE, WW, NN, prev9, wp_err):
    """Properties 0..15 as used by the decoder (index 8 needs props[9] of x-1)."""
    return {
        4: abs(N), 5: abs(W), 6: N, 7: W, 8: W - prev9, 9: W + N - NW, 10: W - NW,
        11: NW - N, 12: N - NE, 13: N - NN, 14: W - WW, 15: wp_err,
    }


def _token_bits(value: int) -> tuple[int, int]:
    token, nbits, _ = _UINT_CONFIG.encode(value)
    return token, nbits


def collect_samples(unit: Unit, predictors: list[int], props: list[int], budget: int,
                    wp_header: WeightedHeader):
    """Sample pixels of ``unit``: returns (prop_rows, token_rows, bit_rows).

    ``prop_rows[j][i]`` is the j-th candidate property of sample i;
    ``token_rows[k][i]`` / ``bit_rows[k][i]`` describe the residual that
    predictor k would leave.
    """
    ch = unit.channels[unit.ci]
    w, h = ch.w, ch.h
    rows = ch.rows
    need_wp = WEIGHTED in predictors or 15 in props
    # Keep about `budget` pixels: every row_stride-th row, col_stride-th column.
    step = max(1, (w * h) // max(1, budget))
    row_stride = max(1, math.isqrt(step))
    col_stride = max(1, step // row_stride)
    prop_rows = [array("q") for _ in props]
    tok_rows = [array("H") for _ in predictors]
    bit_rows = [array("B") for _ in predictors]
    wp = WeightedPredictor(wp_header, w) if need_wp else None
    for y in range(h):
        sampled_row = (y % row_stride) == 0
        if not sampled_row and not need_wp:
            continue
        row = rows[y]
        prev = rows[y - 1] if y else None
        prev2 = rows[y - 2] if y > 1 else None
        prev9 = 0
        for x in range(w):
            W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
            wp_pred = wp_err = 0
            if wp is not None:
                wp_pred, wp_err = wp.predict(x, y, N, W, NE, NW, NN)
            if sampled_row and (x % col_stride) == 0:
                pv = _pixel_props(W, N, NW, NE, WW, NN, prev9, wp_err)
                for j, p in enumerate(props):
                    prop_rows[j].append(pv[p])
                v = row[x]
                for k, pr in enumerate(predictors):
                    t, nb = _token_bits(pack_signed(v - predict_one(pr, W, N, NN, NW, NE, WW, NEE, wp_pred)))
                    tok_rows[k].append(t)
                    bit_rows[k].append(nb)
            prev9 = W + N - NW
            if wp is not None:
                wp.update(row[x], x, y)
    return prop_rows, tok_rows, bit_rows


# ---------------------------------------------------------------- tree learning
class _Costs:
    """Fast entropy cost of token histograms: n*log2(n) - sum c*log2(c)."""

    def __init__(self, n_max: int):
        self.nlogn = [0.0] + [i * math.log2(i) for i in range(1, n_max + 2)]

    def cost(self, hist: list[int], n: int, extra_bits: int) -> float:
        nl = self.nlogn
        s = nl[n]
        for c in hist:
            if c:
                s -= nl[c]
        # A small charge per distinct token approximates the code description.
        return s + extra_bits + 4.0 * sum(1 for c in hist if c)


def _subset_cost(costs: _Costs, idx, tok_rows, bit_rows) -> tuple[float, int]:
    """Best (cost, predictor index) for the samples ``idx``."""
    best = (float("inf"), 0)
    n = len(idx)
    for k in range(len(tok_rows)):
        toks, bits = tok_rows[k], bit_rows[k]
        hist = [0] * 128
        eb = 0
        for i in idx:
            hist[toks[i]] += 1
            eb += bits[i]
        c = costs.cost(hist, n, eb)
        if c < best[0]:
            best = (c, k)
    return best


def learn_subtree(idx, prop_rows, tok_rows, bit_rows, props, predictors, depth, costs: _Costs):
    """Greedily grow the tree for samples ``idx``; returns a nested tree.

    Nested format: ``("leaf", predictor)`` or
    ``("split", prop, splitval, left_subtree, right_subtree)`` where the
    left subtree holds samples with ``property > splitval``.
    """
    leaf_cost, k = _subset_cost(costs, idx, tok_rows, bit_rows)
    leaf = ("leaf", predictors[k])
    if depth == 0 or len(idx) < 200 or not props:
        return leaf
    best = None
    K = len(tok_rows)
    n = len(idx)
    for j, prop in enumerate(props):
        vals = prop_rows[j]
        order = sorted(idx, key=vals.__getitem__)
        # Candidate thresholds: up to 16 quantiles of distinct values.
        cands = set()
        for q in range(1, 17):
            pos = (n * q) // 17
            cands.add(vals[order[pos]])
        cands = sorted(cands)
        if len(cands) < 2 and vals[order[0]] == vals[order[-1]]:
            continue
        # Sweep: samples with value <= t go right, the rest left.
        right_hist = [[0] * 128 for _ in range(K)]
        right_bits = [0] * K
        total_hist = [[0] * 128 for _ in range(K)]
        total_bits = [0] * K
        for k2 in range(K):
            th, tb = total_hist[k2], tok_rows[k2]
            bb = bit_rows[k2]
            s = 0
            for i in idx:
                th[tb[i]] += 1
                s += bb[i]
            total_bits[k2] = s
        pos = 0
        for t in cands:
            while pos < n and vals[order[pos]] <= t:
                i = order[pos]
                for k2 in range(K):
                    right_hist[k2][tok_rows[k2][i]] += 1
                    right_bits[k2] += bit_rows[k2][i]
                pos += 1
            if pos == 0 or pos == n:
                continue
            cr = min(costs.cost(right_hist[k2], pos, right_bits[k2]) for k2 in range(K))
            cl = min(costs.cost([a - b for a, b in zip(total_hist[k2], right_hist[k2])], n - pos,
                                total_bits[k2] - right_bits[k2]) for k2 in range(K))
            total = cr + cl + SPLIT_COST_BITS
            if best is None or total < best[0]:
                best = (total, j, t, pos, order)
    if best is None or best[0] >= leaf_cost:
        return leaf
    _, j, t, pos, order = best
    right_idx = order[:pos]
    left_idx = order[pos:]
    left = learn_subtree(left_idx, prop_rows, tok_rows, bit_rows, props, predictors, depth - 1, costs)
    right = learn_subtree(right_idx, prop_rows, tok_rows, bit_rows, props, predictors, depth - 1, costs)
    if left == right == leaf:
        return leaf
    return ("split", props[j], t, left, right)


def build_tree(units: list[Unit], effort: int, wp_header: WeightedHeader):
    """Learn one subtree per channel kind and join them with static splits.

    Returns ``(flat_tree, subtrees)``; ``subtrees`` maps each kind to its
    nested subtree (used again when encoding pixels).
    """
    settings = EFFORT_SETTINGS[effort]
    by_kind: dict[tuple, list[Unit]] = {}
    for u in units:
        by_kind.setdefault(u.kind, []).append(u)
    subtrees = {}
    for kind, us in by_kind.items():
        meta_like = us[0].channels[us[0].ci].hshift < 0  # palette etc.: keep it simple
        if settings["depth"] == 0 or settings["samples"] == 0:
            subtrees[kind] = ("leaf", settings["predictors"][0] if not meta_like else ZERO)
            continue
        predictors = settings["predictors"]
        props = settings["props"]
        if meta_like:
            props = []
        budget = max(1000, settings["samples"] // len(us))
        merged = None
        for u in us:
            pr, tr, br = collect_samples(u, predictors, props, budget, wp_header)
            if merged is None:
                merged = (pr, tr, br)
            else:
                for a, b in zip(merged[0], pr):
                    a.extend(b)
                for a, b in zip(merged[1], tr):
                    a.extend(b)
                for a, b in zip(merged[2], br):
                    a.extend(b)
        pr, tr, br = merged
        n = len(tr[0])
        if n == 0:
            subtrees[kind] = ("leaf", GRADIENT)
            continue
        costs = _Costs(n)
        subtrees[kind] = learn_subtree(list(range(n)), pr, tr, br, props, predictors,
                                       settings["depth"], costs)

    # Static part: split on stream id (global vs group streams), then channel.
    def channel_splits(kinds):
        kinds = sorted(kinds, key=lambda k: k[1])
        if len(kinds) == 1:
            return subtrees[kinds[0]]
        mid = len(kinds) // 2
        return ("split", 0, kinds[mid - 1][1], channel_splits(kinds[mid:]), channel_splits(kinds[:mid]))

    global_kinds = [k for k in subtrees if not k[0]]
    group_kinds = [k for k in subtrees if k[0]]
    if global_kinds and group_kinds:
        root = ("split", 1, 0, channel_splits(group_kinds), channel_splits(global_kinds))
    else:
        root = channel_splits(global_kinds or group_kinds)
    return bfs_order(root)


# ---------------------------------------------------------------- encoding
def _flatten_for_unit(tree: list[Node], unit: Unit):
    """Tree specialised for this unit: static properties resolved."""
    from .tree import filter_tree
    return filter_tree(tree, unit.ci, unit.stream_id)


def encode_unit(unit: Unit, tree: list[Node], wp_header: WeightedHeader,
                ctxs: array, values: array) -> None:
    """Append (context, packed residual) for every pixel of ``unit``.

    Mirrors the decoder's general path exactly, so the decoder walks to the
    same leaf and computes the same prediction.
    """
    nodes, num_props, uses_wp = _flatten_for_unit(tree, unit)
    ch = unit.channels[unit.ci]
    w, h, rows = ch.w, ch.h, ch.rows
    wp = WeightedPredictor(wp_header, w) if uses_wp else None
    single = len(nodes) == 1
    props = [0] * max(num_props, 16)
    props[0], props[1] = unit.ci, unit.stream_id
    for y in range(h):
        row = rows[y]
        prev = rows[y - 1] if y else None
        prev2 = rows[y - 2] if y > 1 else None
        props[2] = y
        props[9] = 0
        for x in range(w):
            W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
            wp_pred = 0
            if wp is not None:
                wp_pred, props[15] = wp.predict(x, y, N, W, NE, NW, NN)
            if single:
                n = nodes[0]
            else:
                props[3] = x
                props[4] = abs(N)
                props[5] = abs(W)
                props[6] = N
                props[7] = W
                props[8] = W - props[9]
                props[9] = W + N - NW
                props[10] = W - NW
                props[11] = NW - N
                props[12] = N - NE
                props[13] = N - NN
                props[14] = W - WW
                n = nodes[0]
                while n[0] >= 0:
                    n = nodes[n[2]] if props[n[0]] > n[1] else nodes[n[3]]
            _, ctx, pred, offset, mul = n
            v = row[x]
            residual = v - offset - predict_one(pred, W, N, NN, NW, NE, WW, NEE, wp_pred)
            ctxs.append(ctx)
            values.append(pack_signed(residual))
            if wp is not None:
                wp.update(v, x, y)
