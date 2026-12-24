"""Modular encoding: features, MA-tree learning and residual symbols.

The encoder-side counterpart of :mod:`mahi.modular.decode`, written with numpy.
Lossless coding means the encoder already knows every neighbour the decoder
will see, so properties and predictions are computed for whole channels at once.
Only the weighted predictor depends on its own past errors; it runs along
diagonals ``x + 2y``, on which all pixels are independent.

Tree learning is greedy like libjxl's (enc_ma.cc): at each node take the split
that saves most bits, letting each side choose its own predictor, until no split
pays for itself. How much a split must save to be more than overfitting depends on
the image, so the tree is pruned at several strengths and the best is kept.
Leaves are contexts. There can be hundreds, because
:mod:`mahi.entropy_encode` later merges contexts with similar statistics.
"""

from __future__ import annotations

import numpy as np

from ..entropy_encode import DEFAULT_CONFIG, tokenize
from .predict import (WeightedHeader, _DIVLOOKUP, ZERO, LEFT, TOP, SELECT, GRADIENT, WEIGHTED,
                      AVERAGE0, AVERAGE1, AVERAGE2, AVERAGE3, AVERAGE4, TOP_RIGHT, TOP_LEFT, LEFT_LEFT,
                      NUM_NONREF_PROPERTIES)
from .tree import Node, bfs_order

# Per effort: candidate predictors, properties, pixels to learn from, tree depth.
_ALL_PROPS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
_PREDICTORS = [GRADIENT, WEIGHTED, SELECT, LEFT, TOP, AVERAGE4, ZERO]
ALL_PREDICTORS = _PREDICTORS + [AVERAGE0, TOP_RIGHT, TOP_LEFT, LEFT_LEFT, AVERAGE1, AVERAGE2, AVERAGE3]
EFFORT_SETTINGS = {
    1: dict(predictors=[GRADIENT, LEFT, TOP], props=[4, 5, 9, 10, 11, 12], samples=20_000, depth=6, refs=0),
    2: dict(predictors=_PREDICTORS, props=_ALL_PROPS, samples=60_000, depth=24, refs=2),
    3: dict(predictors=_PREDICTORS, props=_ALL_PROPS, samples=600_000, depth=32, refs=2),
}
SPLIT_COST_BITS = 24.0   # a tree node and its context-map entry
PRUNE_BITS = (24.0, 45.0, 80.0, 130.0)  # bits a split must save, tried in turn
FLAT_THINNING = 8        # learn from at least one in this many trivially predicted pixels
BUCKETS = 48             # split thresholds tried per property


class EncChannel:
    """A channel as an array, with the shifts that go with it."""

    __slots__ = ("a", "hshift", "vshift", "_features")

    def __init__(self, a: np.ndarray, hshift: int = 0, vshift: int = 0):
        self.a = np.asarray(a, dtype=np.int64)
        self.hshift, self.vshift = hshift, vshift
        self._features = None

    @property
    def w(self) -> int:
        return self.a.shape[1]

    @property
    def h(self) -> int:
        return self.a.shape[0]

    def same_shape(self, o: "EncChannel") -> bool:
        return self.a.shape == o.a.shape and (self.hshift, self.vshift) == (o.hshift, o.vshift)

    def features(self) -> "Features":
        if self._features is None:
            self._features = Features(self.a)
        return self._features


class Unit:
    """One channel inside one modular stream: what the decoder sees.

    ``kind`` is (is_group_stream, channel index); units of one kind share a
    subtree. ``wp`` is the weighted predictor's parameter set (``WP_MODES``).
    """

    __slots__ = ("channels", "ci", "stream_id", "kind", "wp")

    def __init__(self, channels: list[EncChannel], ci: int, stream_id: int, kind: tuple, wp: int = 0):
        self.channels, self.ci, self.stream_id, self.kind, self.wp = channels, ci, stream_id, kind, wp

    def residual(self, p: int) -> np.ndarray:
        return self.channels[self.ci].features().residual(p, self.wp)

    @property
    def is_meta(self) -> bool:
        return self.channels[self.ci].hshift < 0


# ---------------------------------------------------------------- features
def neighbor_planes(a: np.ndarray):
    """W, N, NW, NE, WW, NN, NEE of every pixel (see predict.neighbors)."""
    W = np.empty_like(a)
    W[:, 1:] = a[:, :-1]
    W[1:, 0] = a[:-1, 0]
    W[0, 0] = 0
    N = W.copy()
    N[1:] = a[:-1]
    NW = W.copy()
    NW[1:, 1:] = a[:-1, :-1]
    NE = N.copy()
    NE[1:, :-1] = a[:-1, 1:]
    NEE = NE.copy()
    NEE[1:, :-2] = a[:-1, 2:]
    NN = N.copy()
    NN[2:] = a[:-2]
    WW = W.copy()
    WW[:, 2:] = a[:, :-2]
    return W, N, NW, NE, WW, NN, NEE


def gradient_plane(W, N, NW):
    return np.clip(W + N - NW, np.minimum(W, N), np.maximum(W, N))


def weighted_planes(a, W, N, NW, NE, NN, mode: int = 0):
    """Prediction and max-error property of the weighted predictor.

    Same arithmetic as predict.WeightedPredictor. There, the error of pixel W
    is added onto the row above; here that is written out as explicit terms.
    """
    hdr = WeightedHeader(mode)
    div = np.array(_DIVLOOKUP, dtype=np.int64)
    h, w = a.shape
    # Padded storage: one row above, two columns left, one right.
    stride = w + 3
    E = np.zeros((4, (h + 1) * stride), dtype=np.int64)
    err = np.zeros((h + 1) * stride, dtype=np.int64)
    pred_out = np.zeros(h * w, dtype=np.int64)
    prop_out = np.zeros(h * w, dtype=np.int64)
    flat = [(p << 3).ravel() for p in (a, W, N, NW, NE, NN)]
    hw = np.array(hdr.w, dtype=np.int64)[:, None]
    for t in range(w + 2 * (h - 1)):
        y = np.arange(max(0, (t - w + 2) // 2), min(h - 1, t // 2) + 1)
        x = t - 2 * y
        at = y * w + x
        pos = (y + 1) * stride + x + 2
        up = pos - stride
        val, vW, vN, vNW, vNE, vNN = (f[at] for f in flat)
        first, last = x == 0, x == w - 1
        eN = E[:, up] + E[:, pos - 1]
        e = (eN + np.where(last, eN, E[:, up + 1])
             + np.where(first, eN, E[:, up - 1] + E[:, pos - 2]))
        shift = np.maximum(np.frexp((e + 1).astype(np.float64))[1] - 6, 0)
        weights = 4 + ((hw * div[e >> shift]) >> shift)
        teW, teN = err[pos - 1], err[up]
        teNW = np.where(first, teN, err[up - 1])
        teNE = np.where(last, teN, err[up + 1])
        p = teW
        for q in (teN, teNW, teNE):
            p = np.where(np.abs(q) > np.abs(p), q, p)
        s = teN + teW
        sub = np.stack((vW + vNE - vN,
                        vN - (((s + teNE) * hdr.p1C) >> 5),
                        vW - (((s + teNW) * hdr.p2C) >> 5),
                        vN - ((teNW * hdr.p3Ca + teN * hdr.p3Cb + teNE * hdr.p3Cc
                               + (vNN - vN) * hdr.p3Cd + (vNW - vW) * hdr.p3Ce) >> 5)))
        weights >>= np.frexp(weights.sum(0).astype(np.float64))[1] - 5
        wsum = weights.sum(0)
        pred = (((wsum >> 1) - 1 + (sub * weights).sum(0)) * div[wsum - 1]) >> 24
        clamp = ((teN ^ teW) | (teN ^ teNW)) <= 0
        lo = np.minimum(np.minimum(vW, vNE), vN)
        hi = np.maximum(np.maximum(vW, vNE), vN)
        pred = np.where(clamp, np.clip(pred, lo, hi), pred)
        pred_out[at] = (pred + 3) >> 3
        prop_out[at] = p
        err[pos] = pred - val
        E[:, pos] = (np.abs(sub - val) + 3) >> 3
    return pred_out.reshape(h, w), prop_out.reshape(h, w)


class Features:
    """Lazily computed properties and predictions of one channel."""

    def __init__(self, a: np.ndarray):
        self.a = a
        self.n = neighbor_planes(a)
        self._cache: dict = {}

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _wp(self, mode: int):
        W, N, NW, NE, _, NN, _ = self.n
        return self._get(("wp", mode), lambda: weighted_planes(self.a, W, N, NW, NE, NN, mode))

    def prediction(self, p: int, wp: int = 0) -> np.ndarray:
        W, N, NW, NE, WW, NN, NEE = self.n
        if p == GRADIENT:
            return self._get("grad", lambda: gradient_plane(W, N, NW))
        if p == WEIGHTED:
            return self._wp(wp)[0]
        if p == ZERO:
            return np.zeros_like(W)
        if p == LEFT:
            return W
        if p == TOP:
            return N
        if p == SELECT:
            return np.where(np.abs(N - NW) < np.abs(W - NW), W, N)
        if p == AVERAGE4:
            s = 6 * N - 2 * NN + 7 * W + WW + NEE + 3 * NE + 8
            return np.where(s >= 0, s >> 4, -(-s >> 4))
        if p in (TOP_RIGHT, TOP_LEFT, LEFT_LEFT):
            return {TOP_RIGHT: NE, TOP_LEFT: NW, LEFT_LEFT: WW}[p]
        pair = {AVERAGE0: (W, N), AVERAGE1: (W, NW), AVERAGE2: (NW, N), AVERAGE3: (N, NE)}.get(p)
        if pair:
            s = pair[0] + pair[1]
            return np.where(s >= 0, s >> 1, -(-s >> 1))
        raise ValueError(p)

    def residual(self, p: int, wp: int = 0) -> np.ndarray:
        """Packed (non-negative) residual under predictor ``p``."""
        def make():
            r = (self.a - self.prediction(p, wp)).ravel()
            return np.where(r >= 0, 2 * r, -2 * r - 1)
        return self._get(("res", p, wp if p == WEIGHTED else 0), make)

    def prop(self, p: int, wp: int = 0) -> np.ndarray:
        W, N, NW, NE, WW, NN, _ = self.n
        if p == 2:
            return np.broadcast_to(np.arange(self.a.shape[0])[:, None], self.a.shape)
        if p == 3:
            return np.broadcast_to(np.arange(self.a.shape[1]), self.a.shape)
        if p == 8:
            g = W + N - NW
            prev = np.zeros_like(g)
            prev[:, 1:] = g[:, :-1]
            return W - prev
        if p == 15:
            return self._wp(wp)[1]
        return {4: lambda: np.abs(N), 5: lambda: np.abs(W), 6: lambda: N, 7: lambda: W,
                9: lambda: W + N - NW, 10: lambda: W - NW, 11: lambda: NW - N, 12: lambda: N - NE,
                13: lambda: N - NN, 14: lambda: W - WW}[p]()

    def as_reference(self) -> list[np.ndarray]:
        """The four properties a later channel may read from this one."""
        def make():
            a = self.a
            left = np.zeros_like(a)
            left[:, 1:] = a[:, :-1]
            top, corner = left.copy(), left.copy()
            top[1:] = a[:-1]
            corner[1:, 1:] = a[:-1, :-1]
            d = a - gradient_plane(left, top, corner)
            return [np.abs(a), a, np.abs(d), d]
        return self._get("ref", make)


def unit_prop(unit: Unit, p: int) -> np.ndarray:
    """Property ``p`` (>= 2) of every pixel of ``unit``, flattened."""
    ch = unit.channels[unit.ci]
    if p < NUM_NONREF_PROPERTIES:
        return ch.features().prop(p, unit.wp).ravel()
    which, part = divmod(p - NUM_NONREF_PROPERTIES, 4)
    refs = [c for c in unit.channels[:unit.ci][::-1] if c.same_shape(ch)]
    if which >= len(refs):
        return np.zeros(ch.a.size, dtype=np.int64)
    return refs[which].features().as_reference()[part].ravel()


# ---------------------------------------------------------------- tree learning
def _edges(v: np.ndarray) -> np.ndarray:
    """Up to BUCKETS thresholds: quantiles of the pixels and of the distinct values."""
    u = np.unique(v)
    if len(u) > BUCKETS:
        s = np.sort(v)
        half = BUCKETS // 2
        u = np.unique(np.concatenate((s[np.linspace(0, len(s) - 1, half + 2).astype(int)[1:-1]],
                                      u[np.linspace(0, len(u) - 1, half + 2).astype(int)[1:-1]])))
    return u[:-1] if u[-1] == v.max() else u


class _Learner:
    """Grows a tree over sampled pixels, each standing for ``weight`` real ones."""

    def __init__(self, codes, edges, props, tokens, weight, predictors, depth, min_gain):
        self.codes, self.edges, self.props = codes, edges, props
        self.predictors, self.depth, self.weight = predictors, depth, weight
        self.K, self.T = len(predictors), int(max(t.max() for t in tokens)) + 1
        self.sym = np.stack([t + k * self.T for k, t in enumerate(tokens)]).astype(np.int64)
        n = np.arange(int(weight.sum()) + 1, dtype=np.float64)
        n[0] = 1
        self.xlogx = n * np.log2(n)
        # Raw bits that follow each token (DEFAULT_CONFIG).
        t = np.arange(self.T)
        self.raw = np.where(t < 16, 0, 3 + ((t - 16) >> 1)).astype(np.float64)
        self.has_raw = self.T > 16
        self.min_gain = min_gain

    def _bits(self, hist, n):
        """Bits to code histograms (last axis: tokens) with ``n`` symbols each."""
        b = self.xlogx[n] - self.xlogx[hist].sum(-1)
        return b + hist @ self.raw if self.has_raw else b

    def grow(self, idx: np.ndarray, depth: int = 0):
        K, T = self.K, self.T
        sym, weight = self.sym[:, idx], self.weight[idx]
        n = int(weight.sum())
        thinned = n != len(idx)
        weights = np.broadcast_to(weight, sym.shape).ravel() if thinned else None

        def count(keys, size):
            h = np.bincount(keys.ravel(), weights, size)
            return h.astype(np.int64) if thinned else h

        total = count(sym, K * T).reshape(K, T)
        cost = self._bits(total, n)
        k = int(cost.argmin())
        leaf = ("leaf", self.predictors[k], float(cost[k]))
        if depth >= self.depth or cost[k] <= self.min_gain:
            return leaf
        best = (cost[k] - self.min_gain, None)
        # Tokens no pixel here has cannot matter: leave them out.
        used = np.flatnonzero(total.any(0))
        t = len(used)
        rank = np.zeros(T, dtype=np.int64)
        rank[used] = np.arange(t)
        sym = rank[sym % T] + (np.arange(K) * t)[:, None]
        small = total[:, used]
        raw = self.raw[used]
        has_raw = raw.any()
        for j, code in enumerate(self.codes):
            c = code[idx].astype(np.int64)
            lo, hi = int(c.min()), int(c.max())
            if lo == hi:
                continue
            q = hi - lo + 1
            low = count(sym + (c - lo) * (K * t), q * K * t).reshape(q, K, t).cumsum(0)[:-1]
            high = small - low
            nl = low[:, 0].sum(1)
            both = -self.xlogx[low].sum(2)
            rest = -self.xlogx[high].sum(2)
            if has_raw:
                both += low @ raw
                rest += high @ raw
            both = both.min(1) + rest.min(1) + self.xlogx[nl] + self.xlogx[n - nl]
            at = int(both.argmin())
            if both[at] < best[0]:
                best = (both[at], (j, lo + at))
        if best[1] is None:
            return leaf
        j, at = best[1]
        above = self.codes[j][idx] > at
        return ("split", self.props[j], int(self.edges[j][at]),
                self.grow(idx[above], depth + 1), self.grow(idx[~above], depth + 1), leaf)


def prune(t, penalty: float):
    """(tree, cost) with every split removed that saves less than ``penalty`` bits."""
    if t[0] == "leaf":
        return t, t[2]
    left, cl = prune(t[3], penalty)
    right, cr = prune(t[4], penalty)
    leaf = t[5]
    if leaf[2] <= cl + cr + penalty:
        return leaf, leaf[2]
    return (*t[:3], left, right, leaf), cl + cr + penalty


def _sample(tokens: list[np.ndarray], budget: int):
    """Pixels to learn from, how many each stands for, and that number for the
    unpredictable ones. Noise gains as much per sample, so it scales the least gain
    a split must show.

    Pixels that every predictor gets right carry little information, and flat
    images consist of them, so they are thinned out more.
    """
    n = len(tokens[0])
    easy = np.ones(n, dtype=bool)
    for t in tokens:
        easy &= t == 0
    weight = np.empty(n, dtype=np.int64)
    hard = max(1, -(-np.count_nonzero(~easy) // budget))
    weight[~easy] = hard
    weight[easy] = max(1, min(FLAT_THINNING, 4 * np.count_nonzero(easy) // budget))
    keep = np.random.default_rng(0).random(n) * weight < 1
    if not keep.any():
        keep[0] = True
    return np.flatnonzero(keep), weight[keep], hard


def learn_subtree(units: list[Unit], settings: dict, literal: np.ndarray | None = None):
    """``literal`` marks the pixels to learn from, if not all."""
    if units[0].is_meta:  # palettes and glyph sheets are small
        settings = dict(settings, predictors=[ZERO, LEFT, TOP, GRADIENT], refs=0,
                        props=[p for p in settings["props"] if p != 15])
    predictors = settings["predictors"]
    if not any(u.channels[u.ci].a.size for u in units):
        return ("leaf", GRADIENT, 0.0)
    tokens = [np.concatenate([tokenize(u.residual(p), DEFAULT_CONFIG)[0]
                              for u in units]) for p in predictors]
    if literal is not None:
        literal = np.flatnonzero(literal)
        if not len(literal):
            return ("leaf", predictors[0], 0.0)
        tokens = [t[literal] for t in tokens]
    pick, weight, hard = _sample(tokens, settings["samples"])
    tokens = [t[pick] for t in tokens]
    if literal is not None:
        pick = literal[pick]
    num_refs = min(settings["refs"], units[0].ci)
    props = settings["props"] + list(range(NUM_NONREF_PROPERTIES, NUM_NONREF_PROPERTIES + 4 * num_refs))
    codes, edges, kept = [], [], []
    for p in props:
        v = np.concatenate([unit_prop(u, p) for u in units])[pick]
        e = _edges(v)
        if len(e):
            kept.append(p)
            edges.append(e)
            codes.append(np.searchsorted(e, v, side="left").astype(np.uint8))
    learner = _Learner(codes, edges, kept, tokens, weight, predictors, settings["depth"],
                       SPLIT_COST_BITS * hard)
    return learner.grow(np.arange(len(pick)))


def learn_trees(units: list[Unit], effort: int, **changes) -> list["LearnedTree"]:
    """The learned tree at each pruning strength (duplicates left out).

    ``changes`` replace entries of ``EFFORT_SETTINGS``.
    """
    by_kind: dict[tuple, list[Unit]] = {}
    for u in units:
        by_kind.setdefault(u.kind, []).append(u)
    full = {k: learn_subtree(us, dict(EFFORT_SETTINGS[effort], **changes)) for k, us in by_kind.items()}
    trees: list[LearnedTree] = []
    for penalty in PRUNE_BITS if effort > 1 else PRUNE_BITS[1:2]:
        t = LearnedTree({k: prune(sub, penalty)[0] for k, sub in full.items()})
        if not trees or t.num_leaves != trees[-1].num_leaves:
            trees.append(t)
    return trees


def copying_trees(units: list[Unit], like: "LearnedTree", literal=None) -> list["LearnedTree"]:
    """Trees that do not predict, so that repeated pixels stay repeated values.

    Meta channels keep their part of ``like``. ``literal`` marks, per unit, the
    pixels no copy covers: the contexts are learned from those. Without it there
    is a single context.
    """
    subtrees = {k: t for k, t in like.subtrees.items() if any(u.kind == k and u.is_meta for u in units)}
    by_kind: dict[tuple, list[int]] = {}
    for i, u in enumerate(units):
        if u.kind not in subtrees:
            by_kind.setdefault(u.kind, []).append(i)
    if literal is None:
        return [LearnedTree({**subtrees, **{k: ("leaf", ZERO, 0.0) for k in by_kind}})]
    settings = dict(EFFORT_SETTINGS[2], predictors=[ZERO])
    full = {k: learn_subtree([units[i] for i in at], settings, np.concatenate([literal[i] for i in at]))
            for k, at in by_kind.items()}
    return [LearnedTree({**subtrees, **{k: prune(t, bits)[0] for k, t in full.items()}}) for bits in PRUNE_BITS[::2]]


class LearnedTree:
    """One subtree per channel kind, joined by static splits."""

    def __init__(self, subtrees: dict):
        self.subtrees = subtrees
        self.flat: list[Node] = bfs_order(self._join())
        self.num_leaves = sum(n.prop < 0 for n in self.flat)

    def _join(self):
        def channel_splits(kinds):
            if len(kinds) == 1:
                return self.subtrees[kinds[0]]
            mid = len(kinds) // 2
            return ("split", 0, kinds[mid - 1][1], channel_splits(kinds[mid:]), channel_splits(kinds[:mid]))

        glob = sorted(k for k in self.subtrees if not k[0])
        group = sorted(k for k in self.subtrees if k[0])
        if glob and group:
            return ("split", 1, 0, channel_splits(group), channel_splits(glob))
        return channel_splits(glob or group)

    def symbols(self, unit: Unit) -> tuple[np.ndarray, np.ndarray]:
        """(contexts, packed residuals) of ``unit`` in coding order."""
        ch = unit.channels[unit.ci]
        ctx = np.zeros(ch.a.size, dtype=np.int64)
        val = np.zeros(ch.a.size, dtype=np.int64)
        static = (unit.ci, unit.stream_id)
        cache: dict[int, np.ndarray] = {}
        stack = [(0, np.arange(ch.a.size))]
        while stack:
            i, idx = stack.pop()
            n = self.flat[i]
            if n.prop < 0:
                ctx[idx] = n.ctx
                val[idx] = unit.residual(n.predictor)[idx]
            elif n.prop < 2:
                stack.append((n.lchild if static[n.prop] > n.splitval else n.rchild, idx))
            else:
                if n.prop not in cache:
                    cache[n.prop] = unit_prop(unit, n.prop)
                high = cache[n.prop][idx] > n.splitval
                stack.append((n.lchild, idx[high]))
                stack.append((n.rchild, idx[~high]))
        return ctx, val


def gradient_bits(a: np.ndarray) -> float:
    """Quick size estimate of a channel: entropy of its gradient residuals."""
    W, N, NW = neighbor_planes(a)[:3]
    r = (a - gradient_plane(W, N, NW)).ravel()
    tok, nbits, _ = tokenize(np.where(r >= 0, 2 * r, -2 * r - 1), DEFAULT_CONFIG)
    c = np.bincount(tok).astype(np.float64)
    c = c[c > 0]
    return float(len(r) * np.log2(len(r)) - (c * np.log2(c)).sum() + nbits.sum())
