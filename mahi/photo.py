"""Adaptive coder for photos: many predictions per sample, mixed bit by bit.

The planes are coded one after the other: alpha, green, red, blue. Each sample is
predicted by locally solved least squares and by simple formulas. Every prediction
gives a probability distribution as wide as its recent errors nearby, and learned
weights combine these, and statistics of repeated contexts, into the probability of
each bit. The decoder repeats all of it, so nothing is sent in advance.

Samples with equal x + 2y (a "front") do not depend on each other, so NumPy handles
them together. All arithmetic is integer, so files decode alike on every machine.
"""

from __future__ import annotations

import numpy as np

from .bitstream import JxlError
from .mixing import LIMIT, TooLong, _tables

ONE = 1 << 30           # probability 1 in the distribution table
TAIL = 2048             # the table covers this many steps to each side
SCALES = 24             # buckets of local error, three per octave
SLOPE = 2               # fronts are x + SLOPE * y
INPUTS = 10             # of the least-squares prediction
SOLVED = (10, 6, 4)     # predictions from the first so many inputs
FORMULAS = 8            # simple predictions
PREDICTIONS = len(SOLVED) + FORMULAS
FADE = 215              # older samples count this / 256 per step in least squares
RIDGE = 4096
CONTEXTS = 6
WEIGHT_SETS = (0, 768, 1280, 1536)  # where each group of weight sets starts
RATE, EARLY_RATE = 30, 300          # learning rates of the weights
MAX_COUNT = 30          # statistics adapt at least this slowly
UNSEEN = 6              # values not seen with the same other channels: 2**-6 as likely

# Neighbours (dx, dy) of a sample: in its own plane, and in finished planes.
OWN = ((-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2), (-2, -1), (1, -2), (-1, -2), (-2, -2),
       (2, -2), (-3, 0), (0, -3))
OTHER = ((0, 0), (-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
ERRORS = ((-1, 0, 4), (0, -1, 4), (-1, -1, 2), (1, -1, 2), (-2, 0, 2), (0, -2, 2), (-2, -1, 1), (1, -2, 1))

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
S29 = np.uint64(29)


def _make_tables():
    logit, squash, rates, trust = _tables()
    # Student's t with 3 degrees of freedom, integrated by Simpson's rule.
    g = [(1 << 50) // ((12288 + j * j) ** 2 >> 8) for j in range(2 * TAIL + 1)]
    area = [0]
    for i in range(TAIL):
        area.append(area[i] + g[2 * i] + 4 * g[2 * i + 1] + g[2 * i + 2])
    half = [v * (ONE // 2) // area[TAIL] for v in area]
    share = [ONE // 2 - v for v in half[:0:-1]] + [ONE // 2 + v for v in half] + [ONE]
    limits = [(19 * (65536, 82570, 104032)[q % 3] << q // 3) >> 16 for q in range(SCALES)]
    return tuple(np.array(v, np.int64) for v in (logit, squash, share, limits, rates, trust))


_cache = None


def _get_tables():
    global _cache
    if _cache is None:
        _cache = _make_tables()
    return _cache


def _mix(h, v):
    with np.errstate(over="ignore"):
        h = (h ^ np.asarray(v).astype(np.uint64)) * GOLDEN
    return h ^ h >> S29


def _seven(e, a: int, b: int, c: int):
    """Sort ``e`` into 7 classes by size and sign."""
    return np.searchsorted(np.array([-c, -b, -a, a + 1, b + 1, c + 1]), e, side="right")


class _Coder:
    """Binary arithmetic coder, the one of mixing.py for a front at a time."""

    def __init__(self, data: bytes | None, below: float = float("inf")):
        self.data, self.below = data, below
        self.out = bytearray()
        self.lo, self.hi = 0, 0xFFFFFFFF
        self.pos = 4
        self.x = int.from_bytes((data[:4] + bytes(4))[:4], "big") if data is not None else 0

    def encode(self, bits: list[int], chances: list[int]) -> None:
        lo, hi, out = self.lo, self.hi, self.out
        for bit, p in zip(bits, chances):
            mid = lo + ((hi - lo) * p >> 16)
            if bit:
                hi = mid
            else:
                lo = mid + 1
            while not (lo ^ hi) >> 24:
                out.append(hi >> 24)
                lo = lo << 8 & 0xFFFFFFFF
                hi = (hi << 8 | 255) & 0xFFFFFFFF
        self.lo, self.hi = lo, hi
        if len(out) >= self.below:
            raise TooLong

    def decode(self, chances: list[int]) -> list[int]:
        lo, hi, x, pos, data = self.lo, self.hi, self.x, self.pos, self.data
        end = len(data)
        bits = []
        for p in chances:
            mid = lo + ((hi - lo) * p >> 16)
            if x <= mid:
                hi = mid
                bits.append(1)
            else:
                lo = mid + 1
                bits.append(0)
            while not (lo ^ hi) >> 24:
                x = (x << 8 | (data[pos] if pos < end else 0)) & 0xFFFFFFFF
                pos += 1
                lo = lo << 8 & 0xFFFFFFFF
                hi = (hi << 8 | 255) & 0xFFFFFFFF
        self.lo, self.hi, self.x, self.pos = lo, hi, x, pos
        if pos > end + 3:  # the encoder ends 3 bytes early
            raise JxlError("truncated .mahi file")
        return bits


class _LeastSquares:
    """Predicts from the inputs, weighted by how well they did nearby.

    The sums of products around each pixel are built from those of older fronts.
    """

    def __init__(self, w: int, h: int):
        n = INPUTS
        self.w = w
        self.rows, self.cols = np.tril_indices(n + 1)
        self.diagonal = np.array([a * (a + 3) // 2 for a in range(n + 1)])
        self.ridge = (self.rows == self.cols) * RIDGE
        size = len(self.rows)
        self.keep = 2 * SLOPE + 1
        self.up = np.zeros((self.keep, h, size), np.int64)  # sums over each column, last fronts
        self.left = np.zeros((h, size), np.int64)           # sums over everything to the left
        self.jumps = []  # columns to the right that earlier fronts cover: (dx, dy, weight)
        dx = 0
        for dy in (1, 2):
            while dx < SLOPE * dy and dx <= 2:
                weight = 65536
                for _ in range(dx + dy):
                    weight = weight * FADE >> 8
                self.jumps.append((dx, dy, weight))
                dx += 1

    def solve(self, f: int, x, y, q):
        """For each pixel, the predictions from the first SOLVED inputs ``q``, times 64."""
        n, count = INPUTS, len(y)
        t = self.left[y] * FADE >> 8
        if x[-1] == 0:
            t[-1] = 0
        for dx, dy, weight in self.jumps:
            a, b = np.searchsorted(y, dy), np.searchsorted(-x, dx - self.w, side="right")
            if a < count and b < count:
                s = max(a, b)
                t[s:] += self.up[(f + dx - SLOPE * dy) % self.keep, y[s] - dy:y[-1] - dy + 1] * weight >> 16
        big = np.maximum(t[:, self.diagonal].max(1), 1)
        bits = np.frexp(big.astype(np.float64))[1]  # bit length: exact, as big < 2**53
        t = (t + self.ridge) >> np.maximum(bits - 30, 0)[:, None]
        # L D L' factorization; the solution comes out while factoring.
        A = np.zeros((n + 1, n + 1, count), np.int64)
        A[self.rows, self.cols] = t.T
        L = np.zeros_like(A)
        z = np.zeros((n, count), np.int64)
        total = np.zeros(count, np.int64)
        out = {}
        for j in range(n):
            z[j] = q[j] << 10
            column = A[j:, j]
            if j:
                z[j] -= (L[j, :j] * z[:j]).sum(0) >> 16
                column = column - (np.einsum("ikb,kb->ib", L[j:, :j], A[j, :j]) >> 16)
            np.clip(z[j], -(1 << 30), 1 << 30, out=z[j])
            column = np.clip(column, -(1 << 31), 1 << 31)
            np.maximum(column[0], 1, out=column[0])
            A[j:, j] = column
            L[j + 1:, j] = np.clip(column[1:] * 65536 // column[0], -(1 << 26), 1 << 26)
            total = total + (z[j] * L[n, j] >> 16)
            out[j + 1] = np.clip(total >> 4, -65536, 65536)
        return [out[k] for k in SOLVED]

    def learn(self, f: int, x, y, q, target) -> None:
        q = np.concatenate([q, target[None]])
        a = (q[self.rows] * q[self.cols]).T << 12
        s = int(y[0] == 0)
        a[s:] += self.up[(f - SLOPE) % self.keep, y[0] - 1 + s:y[-1]] * FADE >> 8
        self.up[f % self.keep, y[0]:y[-1] + 1] = a
        left = self.left[y] * FADE >> 8
        if x[-1] == 0:
            left[-1] = 0
        self.left[y] = a + left


def _code_plane(coder: _Coder, number: int, im, w: int, h: int, done, before, alpha):
    """Code one plane, or fill it in when decoding.

    ``im``: the samples in one row, then one more, 128, that stands for "none yet".
    ``done``: the finished colour planes, and ``before`` the prediction errors of the
    last one. Returns the prediction errors of this plane.
    """
    logit, squash, share, limits, rates, trust = _get_tables()
    slopes = np.diff(share, append=ONE)
    decoding = coder.data is not None
    size = w * h
    yy, xx = np.divmod(np.arange(size), w)
    zeros = np.zeros(size, np.int64)

    def own(dx, dy):
        """Where to find a neighbour in this plane; missing ones are replaced by a near one."""
        missing = (yy + dy < 0) | ((dy == 0) & (xx + dx < 0))
        instead = np.where(yy > 0, (yy - 1) * w + xx, np.where(xx > 0, yy * w + xx - 1, size))
        return np.where(missing, instead, np.maximum(yy + dy, 0) * w + np.clip(xx + dx, 0, w - 1))

    def other(dx, dy):
        return np.clip(yy + dy, 0, h - 1) * w + np.clip(xx + dx, 0, w - 1)

    def distribution(distance, inverse):
        """P(value < distance) of a Student t; ``inverse`` is 1 / its scale."""
        z = distance * inverse >> 12
        i = np.clip((z >> 10) + TAIL, 0, 2 * TAIL)
        return share[i] + (slopes[i] * (z & 1023) >> 10)

    # ---- least-squares inputs: (finished plane or -1, dx, dy)
    causal = [d for d in OWN if d[1] == 0 or d[0] < -SLOPE * d[1]]
    inputs, i_own, i_other = [], 0, 0
    while len(inputs) < INPUTS:
        if done:
            for _ in range(2 if i_other else 1):
                if i_other < len(OTHER):
                    inputs += [(r, *OTHER[i_other]) for r in range(len(done) - 1, -1, -1)]
                    i_other += 1
        inputs += [(-1, *d) for d in causal[i_own:i_own + 2]]
        i_own += 2
    inputs = inputs[:INPUTS]
    is_own = [j for j, t in enumerate(inputs) if t[0] < 0]
    own_at = np.stack([own(dx, dy) for r, dx, dy in inputs if r < 0])
    means = [(r[other(-1, 0)] + r[other(0, -1)] + r[other(-1, -1)] + r[other(1, -1)] + 2) >> 2 for r in done]
    fixed_inputs = np.zeros((INPUTS, size), np.int64)
    for j, (r, dx, dy) in enumerate(inputs):
        if r >= 0:
            fixed_inputs[j] = done[r][other(dx, dy)] - means[r]
    near_at = np.stack([own(*d) for d in ((-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2))])

    # ---- what the last finished plane adds to each formula
    last = done[-1] if done else zeros
    detail = last - means[-1] if done else zeros
    r0, rw, rn, rnw, rne, rww, rnn = (
        last[other(*d)] for d in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2)))
    adds = np.stack([detail * 3 >> 2, r0 - rw - rn + rnw, r0 - rw, r0 - rn, r0 - rw - rne + rn,
                     r0 - 2 * rn + rnn, 2 * r0 - rw - rne, r0 - 2 * rw + rww])

    # ---- errors nearby
    error_weights = np.array([e[2] for e in ERRORS])
    inside = np.stack([(xx + dx >= 0) & (xx + dx < w) & (yy + dy >= 0) for dx, dy, _ in ERRORS])
    errors_at = np.where(inside, np.stack([(yy + dy) * w + xx + dx for dx, dy, _ in ERRORS]), size)
    inside_weight = (inside * error_weights[:, None]).sum(0)
    errors = np.zeros((size + 1, PREDICTIONS + 1), np.int64)
    signed = np.zeros(size + 1, np.int64)
    if before is None:
        around = before_w = before_n = before_0 = zeros
    else:
        a = np.abs(before)
        around = (4 * a[:size] + 2 * (a[other(1, 0)] + a[other(0, 1)] + a[other(-1, 0)] + a[other(0, -1)])) // 12
        around = np.searchsorted(np.array([16, 40, 80, 140, 240, 400, 700]), around, side="right")
        before_0 = before[:size]
        before_w = np.where(xx > 0, before[np.arange(size) - 1], 0)
        before_n = np.where(yy > 0, before[np.arange(size) - w], 0)
    left = np.where(xx > 0, np.arange(size) - 1, size)
    up = np.where(yy > 0, np.arange(size) - w, size)

    # ---- statistics: sums and counts
    scale_n = np.full((PREDICTIONS + 1) * SCALES, 2)
    scale_sum = np.tile(2 * limits, PREDICTIONS + 1)
    wide_n = np.full(2 * SCALES * 8, 2)
    wide_sum = np.tile(np.repeat(2 * limits, 8), 2)
    bias_sum, bias_n = np.zeros(4 * 343, np.int64), np.zeros(4 * 343, np.int64)
    bias_start = np.arange(4)[:, None] * 343
    if done:
        seen = np.zeros((65536, 256), np.uint8)  # samples met with the same other channels
        others = last if len(done) == 1 else done[-2] * 256 + last
        edges = np.arange(255) * 64 + 32
    bits = 16
    while bits < 20 and 1 << bits < 2 * size:
        bits += 1
    slot_shift = np.uint64(64 - bits)
    slot_start = (np.arange(CONTEXTS) << bits)[:, None]
    slot_p = np.full(CONTEXTS << bits, 32768)
    slot_n = np.zeros(CONTEXTS << bits, np.int64)
    slot_check = np.zeros(CONTEXTS << bits, np.int64)

    # ---- mixing weights
    dense = PREDICTIONS + 2 + bool(done)  # inputs from distributions
    everything = dense + 2 * CONTEXTS + 1
    weights = np.zeros((WEIGHT_SETS[-1] + 2048, everything), np.int64)
    weights[:, :dense] = 71680 // (PREDICTIONS + 4)
    used = np.zeros(len(weights), np.int64)
    set_start = np.array(WEIGHT_SETS)[:, None]

    # ---- contexts: the finished planes here, alone or with neighbours
    key = np.full(size, number + 1, np.uint64)
    for r in done:
        key = _mix(key, r)
    key = _mix(key, alpha if alpha is not None else zeros)
    key1, key2, key3, key6 = (_mix(key, i) for i in (1, 2, 3, 6))
    plain = _mix(np.uint64(77), number)
    plain4, plain8 = _mix(plain, 4), _mix(plain, 8)

    solver = _LeastSquares(w, h)
    each = np.arange(PREDICTIONS + 1)[:, None]
    for f in range(w + SLOPE * (h - 1)):
        y = np.arange((f - w + SLOPE) // SLOPE if f > w - 1 else 0, min(h - 1, f // SLOPE) + 1)
        count = len(y)
        if not count:  # images narrower than the slope
            continue
        x = f - SLOPE * y
        at = y * w + x

        # ---- predictions, times 64
        near = im[near_at[:, at]]
        W, N, NW, NE, WW, NN = near
        mean = (W + N + NW + NE + 2) >> 2
        base = mean + ((W + N - 2 * mean + 2) >> 2)
        add = adds[:, at]
        start = base + add[0]
        q = fixed_inputs[:, at]
        q[is_own] = im[own_at[:, at]] - mean
        guess = np.empty((PREDICTIONS + 1, count), np.int64)
        for k, part in enumerate(solver.solve(f, x, y, q)):
            guess[k] = start * 64 + part
        s = len(SOLVED)
        guess[s:-1] = (np.stack([base, W + N - NW, W, N, W + NE - N, 2 * N - NN, W + NE, 2 * W - WW]) + add) * 64
        guess[s + 6] >>= 1
        np.clip(guess[:-1], 0, 16320, out=guess[:-1])

        # ---- blend them by their errors nearby, then correct its usual error
        local = np.einsum("jbk,j->kb", errors[errors_at[:, at]], error_weights)
        weight = inside_weight[at]
        local = np.where(weight > 0, local // np.maximum(weight, 1), 256)
        level = np.searchsorted(limits[1:], local * 9 >> 3, side="right")
        r = (1 << 20) // (local[:-1] + 20)
        good = ((r * r * r >> 15) >> 4) + 1
        blend = (good * guess[:-1]).sum(0) // good.sum(0)
        texture = np.searchsorted(np.array([3, 8, 16, 28, 48, 80, 140]), np.abs(near - mean).sum(0), side="right")
        nearby = around[at]
        rough = blend >> 6
        ew, en = signed[left[at]], signed[up[at]]
        bias = np.stack([
            _seven(ew, 20, 96, 320) * 7 + _seven(en, 20, 96, 320),
            (_seven(before_0[at], 20, 96, 320) * 7 + _seven(ew - before_w[at], 20, 96, 320)) * 7
            + _seven(en - before_n[at], 20, 96, 320),
            (_seven(W * 64 - blend, 96, 320, 1000) * 7 + _seven(N * 64 - blend, 96, 320, 1000)) * 7
            + _seven(NE * 64 - blend, 96, 320, 1000),
            (_seven(2 * W - WW - rough, 2, 8, 24) * 7 + _seven(2 * N - NN - rough, 2, 8, 24)) * 7
            + _seven(detail[at], 3, 12, 40)]) + bias_start
        blend = np.clip(blend + ((bias_sum[bias] * 4 // (bias_n[bias] + 8)).sum(0) >> 2), 0, 16320)
        guess[-1] = blend

        # ---- how wide each distribution is; the blend has two
        narrow = level + each * SCALES
        wide = np.stack([level[-1] * 8 + texture, level[-1] * 8 + nearby + SCALES * 8])
        width = np.maximum((wide_sum[wide] // wide_n[wide]).sum(0) >> 1, 4)
        inverse = np.concatenate([np.maximum(scale_sum[narrow] // scale_n[narrow], 4), width[None]])
        inverse = (1 << 27) // np.clip(inverse * 58 >> 6, 2, 1 << 20)
        centre = np.concatenate([guess, blend[None]])
        lo = np.zeros((PREDICTIONS + 2, count), np.int64)
        hi = np.full((PREDICTIONS + 2, count), ONE)
        variety = 0
        if done:  # the blend again, but preferring values already seen here
            known = seen[others[at]]
            each_value = np.empty((count, 256), np.int64)
            each_value[:, :255] = distribution(edges - blend[:, None], inverse[-1][:, None])
            each_value[:, 255] = ONE
            each_value[:, 1:] -= each_value[:, :-1].copy()
            mass = np.zeros((count, 257), np.int64)
            np.cumsum(np.where(known, each_value, each_value >> UNSEEN) + 64, axis=1, out=mass[:, 1:])
            values = known.sum(1)
            variety = np.searchsorted(np.array([1, 4, 12]), values, side="right")
            any_known = values > 0
            row = np.arange(count)

        contexts = np.stack([
            key1[at], _mix(key2[at], W), _mix(key3[at], N), _mix(_mix(plain4, W), N),
            _mix(key6[at], W << 8 | N), _mix(_mix(plain8, W << 16 | N << 8 | NW), NE)])
        node = np.ones(count, np.int64)
        X = np.empty((everything, count), np.int64)
        X[-1] = 512
        sets = np.empty((4, count), np.int64)
        by_level = level[-1] * 4 + variety
        by_texture = texture * 8 + nearby
        by_ends = level[0] // 2 * 16 + level[-2] // 2

        # ---- eight yes/no questions per sample: 1 means the upper half
        for d in range(8):
            half = 128 >> d
            first = node << (8 - d) & 255
            middle = first + half
            split = middle * 64 - 32
            part = np.minimum(np.maximum(distribution(split - centre, inverse), lo), hi)
            X[:PREDICTIONS + 2] = logit[(hi - part + 64 << 16) // (hi - lo + 128)]
            if done:
                top = mass[row, middle + half]
                X[PREDICTIONS + 2] = np.where(
                    any_known, logit[(top - mass[row, middle] << 16) // (top - mass[row, first])], 0)
            hashed = _mix(contexts, node)
            slot = (hashed >> slot_shift).astype(np.int64) + slot_start
            check = (hashed & np.uint64(255)).astype(np.int64)
            n = np.where(slot_check[slot] == check, slot_n[slot], 0)
            p = np.where(n > 0, slot_p[slot], 32768)
            X[dense:-1:2] = np.where(n > 0, logit[p], 0)
            X[dense + 1:-1:2] = (p - 32768) * trust[n] >> 19
            sets[0] = d * 96 + by_level
            sets[1] = d * 64 + by_texture
            sets[2] = d * 32 + np.clip((split - blend) * 4 // (width + 12) + 16, 0, 31)
            sets[3] = d * 256 + by_ends
            sets += set_start
            z = np.clip(np.einsum("sbk,kb->sb", weights[sets], X) >> 16, -LIMIT, LIMIT)
            chances = squash[(z.sum(0) >> 2) + LIMIT].tolist()
            if decoding:
                bit = np.array(coder.decode(chances))
            else:
                bit = im[at] >> (7 - d) & 1
                coder.encode(bit.tolist(), chances)
            upper = bit == 1
            node = node * 2 + bit
            lo, hi = np.where(upper, part, lo), np.where(upper, hi, part)
            e = ((bit << 16) - squash[z + LIMIT]) * (RATE + EARLY_RATE * 64 // (64 + used[sets]))
            np.add.at(weights, sets, (X.T * e[..., None] + (1 << 24)) >> 25)
            np.add.at(used, sets, 1)
            slot_p[slot] = np.clip(p + ((bit * 65535 - p) * rates[n] >> 16), 1, 65535)
            slot_n[slot] = np.minimum(n + 1, MAX_COUNT)
            slot_check[slot] = check

        # ---- learn from the samples. NumPy 2.5.5 adds wrong numbers if np.add.at has to
        # broadcast its values, hence np.stack.
        v = node & 255
        im[at] = v
        e = np.abs(v * 64 - guess)
        errors[at] = e.T
        np.add.at(scale_sum, narrow, e)
        np.add.at(scale_n, narrow, 1)
        e = v * 64 - blend
        signed[at] = e
        np.add.at(wide_sum, wide, np.stack([np.abs(e)] * 2))
        np.add.at(wide_n, wide, 1)
        np.add.at(bias_sum, bias, np.stack([e] * 4))
        np.add.at(bias_n, bias, 1)
        for total, n, most in ((scale_sum, scale_n, 400), (wide_sum, wide_n, 400), (bias_sum, bias_n, 250)):
            total[n > most] >>= 1
            n[n > most] >>= 1
        if done:
            seen[others[at], v] = 1
        solver.learn(f, x, y, q, v - start)
    return signed


def _run(coder: _Coder, planes, w: int, h: int) -> None:
    """``planes``: (channels, w * h + 1) samples, alpha last; filled in when decoding."""
    colors = 3 if len(planes) >= 3 else 1
    alpha = None
    if len(planes) > colors:
        _code_plane(coder, 3, planes[colors], w, h, [], None, None)
        alpha = planes[colors, :-1]
    done, errors = [], None
    for c in (1, 0, 2) if colors == 3 else (0,):
        errors = _code_plane(coder, c, planes[c], w, h, done, errors, alpha)
        done = done + [planes[c, :-1]]


def encode_planes(planes, below: float = float("inf")) -> bytes:
    """Code 1 to 4 planes of 8-bit samples (lists of rows, alpha last).

    Gives up with TooLong once the result has ``below`` bytes.
    """
    a = np.array(planes, dtype=np.int64)
    channels, h, w = a.shape
    samples = np.full((channels, w * h + 1), 128, np.int64)
    samples[:, :-1] = a.reshape(channels, -1)
    coder = _Coder(None, below)
    _run(coder, samples, w, h)
    coder.out.append((coder.lo >> 24) + 1)
    return bytes(coder.out)


def decode_planes(data: bytes, w: int, h: int, channels: int) -> list[list[list[int]]]:
    samples = np.full((channels, w * h + 1), 128, np.int64)
    coder = _Coder(data)
    _run(coder, samples, w, h)
    if coder.pos != len(data) + 3:
        raise JxlError("damaged .mahi file: it has extra bytes")
    return samples[:, :-1].reshape(channels, h, w).tolist()
