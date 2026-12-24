"""Adaptive coder for photos: many predictions per sample, mixed bit by bit.

The planes are coded in the order alpha, green, red, blue. Each sample is predicted by locally solved least squares and by simple formulas. Every prediction
gives a probability distribution as wide as its recent errors nearby, and learned
weights combine these, and statistics of repeated contexts, into the probability of
each bit. The decoder repeats all of it, so nothing is sent in advance.

Samples with equal x + 2y (a "front") do not depend on each other, so NumPy handles
them together. A plane may follow the one before at a distance of a few fronts; then one
step codes a front of every plane, which is faster as the arrays are longer. (In files of
the first version, a plane starts when the one before is finished.) Arithmetic is integer,
or exact where floating point is faster, so files decode alike on every machine.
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
DISTANCE = 4            # fronts between a colour plane and the next: they look 3 ahead in finished planes
UNSEEN = 6              # values not seen with the same other channels: 2**-6 as likely

# Neighbours (dx, dy) of a sample: in its own plane, and in finished planes.
OWN = ((-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2), (-2, -1), (1, -2), (-1, -2), (-2, -2),
       (2, -2), (-3, 0), (0, -3))
OTHER = ((0, 0), (-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
ERRORS = ((-1, 0, 4), (0, -1, 4), (-1, -1, 2), (1, -1, 2), (-2, 0, 2), (0, -2, 2), (-2, -1, 1), (1, -2, 1))

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
S29 = np.uint64(29)

DENSE = PREDICTIONS + 3                 # inputs of the mixer from distributions
EVERYTHING = DENSE + 2 * CONTEXTS + 1   # with those from contexts, and a constant
ALL_SETS = WEIGHT_SETS[-1] + 2048
SET_START = np.array(WEIGHT_SETS)[:, None]
BIAS_START = np.arange(4)[:, None] * 343
EACH = np.arange(PREDICTIONS + 1)[:, None]
INPUT_NUMBERS = np.arange(EVERYTHING)
CONTEXT_NUMBERS = np.arange(CONTEXTS)[:, None]
VALUES = np.arange(256) * 64 + 32       # the upper end of each value
BLOCK = 24              # samples whose 256 values are handled at once: these must fit into the cache
NEARBY = np.array([16, 40, 80, 140, 240, 400, 700])
TEXTURES = np.array([3, 8, 16, 28, 48, 80, 140])
VARIETIES = np.array([1, 4, 12])
KEYS = np.array([1, 2, 3, 6])[:, None]
PLAIN = np.array([4, 8])[:, None]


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
    slopes = [b - a for a, b in zip(share, share[1:] + [ONE])]
    # The large ones in few bytes, as they are read at random places: they should fit into the cache.
    return tuple(np.array(v, t) for v, t in (
        (logit, np.int16), (squash, np.uint16), (share, np.int32), (slopes, np.int32),
        (limits, np.int64), (rates, np.int64), (trust, np.int64)))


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


def _clip(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)  # np.clip is slower for short arrays


def _divide(a, b):
    """a // b by floating point, which is faster. Exact as long as abs(a) < 2**53."""
    return np.floor(a / b).astype(np.int64)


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

    def __init__(self, w: int, h: int, planes: int):
        n = INPUTS
        self.w = w
        self.rows, self.cols = np.tril_indices(n + 1)
        self.diagonal = np.array([a * (a + 3) // 2 for a in range(n + 1)])
        self.ridge = (self.rows == self.cols) * RIDGE
        size = len(self.rows)
        self.keep = 2 * SLOPE + 1
        self.none = planes * h  # a row of zeros
        self.up = np.zeros((self.keep, planes * h + 1, size), np.int64)  # sums over each column, last fronts
        self.left = np.zeros((planes * h, size), np.int64)               # sums over everything to the left
        self.jumps = []  # columns to the right that earlier fronts cover: (dx, dy, weight)
        dx = 0
        for dy in (1, 2):
            while dx < SLOPE * dy and dx <= 2:
                weight = 65536
                for _ in range(dx + dy):
                    weight = weight * FADE >> 8
                self.jumps.append((dx, dy, weight))
                dx += 1

    def solve(self, step: int, x, y, row, q):
        """For each pixel, the predictions from the first SOLVED inputs ``q``, times 64.

        ``row``: y, counted on from plane to plane."""
        n, count = INPUTS, len(y)
        t = self.left[row] * FADE >> 8
        t[x == 0] = 0
        self.faded = t.copy()
        for dx, dy, weight in self.jumps:
            above = np.where((y >= dy) & (x < self.w - dx), row - dy, self.none)
            t += self.up[(step + dx - SLOPE * dy) % self.keep][above] * weight >> 16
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
            zj = q[j] << 10
            column = A[j:, j]
            if j:
                zj -= (L[j, :j] * z[:j]).sum(0) >> 16
                column = column - (np.einsum("ikb,kb->ib", L[j:, :j], A[j, :j]) >> 16)
            z[j] = _clip(zj, -(1 << 30), 1 << 30)
            column = _clip(column, -(1 << 31), 1 << 31)
            np.maximum(column[0], 1, out=column[0])
            A[j:, j] = column
            L[j + 1:, j] = _clip(_divide(column[1:] * 65536, column[0]), -(1 << 26), 1 << 26)
            total = total + (z[j] * L[n, j] >> 16)
            out[j + 1] = _clip(total >> 4, -65536, 65536)
        return [out[k] for k in SOLVED]

    def learn(self, step: int, y, row, q, target) -> None:
        """Must follow :meth:`solve` for the same pixels."""
        q = np.concatenate([q, target[None]])
        a = (q[self.rows] * q[self.cols]).T << 12
        a += self.up[(step - SLOPE) % self.keep][np.where(y > 0, row - 1, self.none)] * FADE >> 8
        self.up[step % self.keep, row] = a
        a += self.faded
        self.left[row] = a


class _Planes:
    """Codes planes, or fills them in when decoding.

    ``im`` holds the planes in the order of coding, one after the other, and two more
    samples: 128, that stands for "none yet", and 0, for planes that do not exist.
    ``numbers``: what each plane is: 0 red or grey, 1 green, 2 blue, 3 alpha.
    """

    def __init__(self, coder: _Coder, im, w: int, h: int, numbers: list[int]):
        self.coder, self.im, self.w, self.h, self.numbers = coder, im, w, h, numbers
        planes, size = len(numbers), w * h
        self.size, self.none, self.zero = size, planes * size, planes * size + 1
        self.yy, self.xx = np.divmod(np.arange(size), w)
        colors = [i for i, c in enumerate(numbers) if c < 3]
        self.done = [colors[:colors.index(i)] if i in colors else [] for i in range(planes)]
        self.alpha = [i for i, c in enumerate(numbers) if c == 3]

        # Where the neighbours of each sample are, by plane.
        kinds = []
        self.places, self.errors_at, self.signed_at = (
            np.empty((n, planes * size), np.int32) for n in (6 + INPUTS + 15, len(ERRORS), 9))
        for i in range(planes):
            done = self.done[i]
            inputs = self._inputs(len(done))
            kinds.append([0 if r < 0 else len(done) - r for r, _, _ in inputs])
            last, prev = (done[::-1] + [None, None])[:2]
            first, second = (done + [None, None])[:2]
            alpha = self.alpha[0] if self.alpha and i in colors else None
            here = slice(i * size, (i + 1) * size)
            fill = [(self._own, i, *d) for d in ((-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2))]
            fill += [(self._own, i, dx, dy) if r < 0 else (self._other, done[r], dx, dy) for r, dx, dy in inputs]
            fill += [(self._other, last, *d) for d in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2))]
            fill += [(self._other, prev, *d) for d in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, -1))]
            fill += [(self._other, p, 0, 0) for p in (first, second, alpha)]
            for k, (find, *what) in enumerate(fill):
                self.places[k, here] = find(*what)
            for k, (dx, dy, _) in enumerate(ERRORS):
                self.errors_at[k, here] = self._exact(i, dx, dy)
            fill = [(self._other, last, *d, self.none) for d in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1))]
            fill += [(self._exact, p, *d) for p in (last, i) for d in ((-1, 0), (0, -1))]
            for k, (find, *what) in enumerate(fill):
                self.signed_at[k, here] = find(*what)
        self.kinds = np.array(kinds).T

        # ---- statistics: sums and counts
        self.errors = np.zeros((planes * size + 1, PREDICTIONS + 1), np.int32)
        self.signed = np.zeros(planes * size + 1, np.int64)
        self.error_weights = np.array([e[2] for e in ERRORS])
        self.inside_weight = ((self.errors_at[:, :size] < self.none) * self.error_weights[:, None]).sum(0)
        limits = _get_tables()[4]
        self.scale_n = np.full(planes * (PREDICTIONS + 1) * SCALES, 2)
        self.scale_sum = np.tile(2 * limits, planes * (PREDICTIONS + 1))
        self.wide_n = np.full(planes * 2 * SCALES * 8, 2)
        self.wide_sum = np.tile(np.repeat(2 * limits, 8), planes * 2)
        self.bias_sum, self.bias_n = np.zeros(planes * 4 * 343, np.int64), np.zeros(planes * 4 * 343, np.int64)
        self.after = planes - sum(map(bool, self.done))  # planes from here on have finished ones
        self.seen = np.zeros(((planes - self.after) * 65536, 256), np.uint8)  # samples met with the same other channels
        bits = 16
        while bits < 20 and 1 << bits < 2 * size:
            bits += 1
        self.bits = bits
        self.slot_p = np.full(planes * CONTEXTS << bits, 32768, np.int32)
        self.slot_n = np.zeros(planes * CONTEXTS << bits, np.uint8)
        self.slot_check = np.zeros(planes * CONTEXTS << bits, np.uint8)
        self.weights = np.zeros((planes * ALL_SETS, EVERYTHING), np.int64)
        self.weights[:, :DENSE] = 71680 // (PREDICTIONS + 4)
        self.used = np.zeros(planes * ALL_SETS, np.int64)
        self.solver = _LeastSquares(w, h, planes)

    def _own(self, plane: int, dx: int, dy: int):
        """Where to find a neighbour in the same plane; missing ones are replaced by a near one."""
        xx, yy, w = self.xx, self.yy, self.w
        start = plane * self.size
        missing = (yy + dy < 0) | ((dy == 0) & (xx + dx < 0))
        instead = np.where(yy > 0, start + (yy - 1) * w + xx, np.where(xx > 0, start + yy * w + xx - 1, self.none))
        at = np.where(missing, instead, start + np.maximum(yy + dy, 0) * w + _clip(xx + dx, 0, w - 1))
        return at

    def _other(self, plane, dx: int, dy: int, instead=None):
        """The same in a finished plane, or ``instead`` if there is none."""
        if plane is None:
            return self.zero if instead is None else instead
        at = _clip(self.yy + dy, 0, self.h - 1) * self.w + _clip(self.xx + dx, 0, self.w - 1)
        return at + plane * self.size

    def _exact(self, plane, dx: int, dy: int):
        """The same, but missing ones are not replaced."""
        if plane is None:
            return self.none
        x, y = self.xx + dx, self.yy + dy
        inside = (x >= 0) & (x < self.w) & (y >= 0)
        return np.where(inside, plane * self.size + y * self.w + x, self.none)

    @staticmethod
    def _inputs(done: int):
        """The inputs of least squares: (number of a finished plane or -1, dx, dy)."""
        causal = [d for d in OWN if d[1] == 0 or d[0] < -SLOPE * d[1]]
        inputs, i_own, i_other = [], 0, 0
        while len(inputs) < INPUTS:
            if done:
                for _ in range(2 if i_other else 1):
                    if i_other < len(OTHER):
                        inputs += [(r, *OTHER[i_other]) for r in range(done - 1, -1, -1)]
                        i_other += 1
            inputs += [(-1, *d) for d in causal[i_own:i_own + 2]]
            i_own += 2
        return inputs[:INPUTS]

    def run(self, together: bool) -> None:
        """Code all planes, side by side if ``together``."""
        planes = range(len(self.numbers))
        front = self.xx + SLOPE * self.yy
        starts, start = [], 0
        for i in planes:
            if i:  # nobody looks ahead in alpha
                start += DISTANCE if self.done[i] else 1
            starts.append(start)
        for group in [list(planes)] if together else [[i] for i in planes]:
            step = np.concatenate([front + (starts[i] if together else 0) for i in group])
            order = np.argsort(step, kind="stable")  # by plane, then by y
            ends = np.cumsum(np.bincount(step)).tolist()
            order += group[0] * self.size
            begin = 0
            for f, end in enumerate(ends):
                if end > begin:  # there may be none in images narrower than the slope
                    self._step(f, order[begin:end])
                begin = end

    def _step(self, f: int, at) -> None:
        """Code the samples ``at``, that do not depend on each other."""
        logit, squash, share, slopes, limits, rates, trust = _get_tables()
        coder, im, errors, signed, seen = self.coder, self.im, self.errors, self.signed, self.seen
        weights, flat_weights, used = self.weights, self.weights.reshape(-1), self.used
        slot_p, slot_n, slot_check = self.slot_p, self.slot_n, self.slot_check
        decoding = coder.data is not None
        count = len(at)
        plane, position = np.divmod(at, self.size)
        y, x = np.divmod(position, self.w)
        row = y + plane * self.h
        everyone = np.arange(count)
        tail = int(np.searchsorted(plane, self.after))  # samples from here on have finished planes

        def distribution(distance, inverse):
            """P(value < distance) of a Student t; ``inverse`` is 1 / its scale."""
            z = distance * inverse >> 12
            i = _clip((z >> 10) + TAIL, 0, 2 * TAIL)
            return share[i] + (slopes[i] * (z & 1023) >> 10)

        # ---- predictions, times 64
        values = im[self.places[:, at]]
        near = values[:6]
        W, N, NW, NE, WW, NN = near
        q = values[6:6 + INPUTS]
        r0, rw, rn, rnw, rne, rww, rnn, s0, sw, sn, snw, sne, first, second, alpha = values[6 + INPUTS:]
        mean = (W + N + NW + NE + 2) >> 2
        last_mean = (rw + rn + rnw + rne + 2) >> 2
        q -= np.stack([mean, last_mean, (sw + sn + snw + sne + 2) >> 2])[self.kinds[:, plane], everyone]
        base = mean + ((W + N - 2 * mean + 2) >> 2)
        # What the last finished plane adds to each formula.
        detail = r0 - last_mean
        add = np.stack([detail * 3 >> 2, r0 - rw - rn + rnw, r0 - rw, r0 - rn, r0 - rw - rne + rn,
                        r0 - 2 * rn + rnn, 2 * r0 - rw - rne, r0 - 2 * rw + rww])
        start = base + add[0]
        guess = np.empty((PREDICTIONS + 1, count), np.int64)
        for k, part in enumerate(self.solver.solve(f, x, y, row, q)):
            guess[k] = start * 64 + part
        s = len(SOLVED)
        guess[s:-1] = (np.stack([base, W + N - NW, W, N, W + NE - N, 2 * N - NN, W + NE, 2 * W - WW]) + add) * 64
        guess[s + 6] >>= 1
        guess[:-1] = _clip(guess[:-1], 0, 16320)

        # ---- blend them by their errors nearby, then correct its usual error
        local = np.einsum("jbk,j->kb", errors[self.errors_at[:, at]], self.error_weights, dtype=np.int64)
        weight = self.inside_weight[position]
        local = np.where(weight > 0, local // np.maximum(weight, 1), 256)
        level = np.searchsorted(limits[1:], local * 9 >> 3, side="right")
        r = (1 << 20) // (local[:-1] + 20)
        good = ((r * r * r >> 15) >> 4) + 1
        blend = (good * guess[:-1]).sum(0) // good.sum(0)
        texture = np.searchsorted(TEXTURES, np.abs(near - mean).sum(0), side="right")
        e0, e1, e2, e3, e4, before_w, before_n, ew, en = signed[self.signed_at[:, at]]
        nearby = np.searchsorted(NEARBY, (4 * np.abs(e0) + 2 * (np.abs(e1) + np.abs(e2) + np.abs(e3) + np.abs(e4))) // 12,
                                 side="right")
        rough = blend >> 6
        a, b, c = _seven(np.stack([ew, en, e0, ew - before_w, en - before_n]), 20, 96, 320), _seven(
            np.stack([W, N, NE]) * 64 - blend, 96, 320, 1000), _seven(
            np.stack([2 * W - WW, 2 * N - NN]) - rough, 2, 8, 24)
        bias = np.stack([a[0] * 7 + a[1], (a[2] * 7 + a[3]) * 7 + a[4], (b[0] * 7 + b[1]) * 7 + b[2],
                         (c[0] * 7 + c[1]) * 7 + _seven(detail, 3, 12, 40)]) + BIAS_START + plane * 4 * 343
        blend = _clip(blend + ((self.bias_sum[bias] * 4 // (self.bias_n[bias] + 8)).sum(0) >> 2), 0, 16320)
        guess[-1] = blend

        # ---- how wide each distribution is; the blend has two
        narrow = level + EACH * SCALES + plane * (PREDICTIONS + 1) * SCALES
        wide = np.stack([level[-1] * 8 + texture, level[-1] * 8 + nearby + SCALES * 8]) + plane * 2 * SCALES * 8
        width = np.maximum((self.wide_sum[wide] // self.wide_n[wide]).sum(0) >> 1, 4)
        inverse = np.concatenate([np.maximum(self.scale_sum[narrow] // self.scale_n[narrow], 4), width[None]])
        inverse = (1 << 27) // _clip(inverse * 58 >> 6, 2, 1 << 20)
        centre = np.concatenate([guess, blend[None]])
        lo = np.zeros((PREDICTIONS + 2, count), np.int64)
        hi = np.full((PREDICTIONS + 2, count), ONE)
        variety = np.zeros(count, np.int64)
        if tail < count:  # the blend again, but preferring values already seen here
            other = s0[tail:] * 256 + r0[tail:] + (plane[tail:] - self.after) * 65536
            known = seen[other]
            mass = np.zeros((count - tail, 257), np.int64)
            for i in range(0, count - tail, BLOCK):
                part = slice(tail + i, tail + i + BLOCK)
                each_value = distribution(VALUES - blend[part, None], inverse[-1][part, None]).astype(np.int64)
                each_value[:, -1] = ONE
                each_value[:, 1:] -= each_value[:, :-1].copy()
                here = known[i:i + BLOCK]
                np.cumsum(np.where(here, each_value, each_value >> UNSEEN) + 64, axis=1, out=mass[i:i + BLOCK, 1:])
            different = known.sum(1)
            variety[tail:] = np.searchsorted(VARIETIES, different, side="right")
            any_known = different > 0
            mass = mass.ravel()
            mass_at = np.arange(count - tail) * 257

        # ---- contexts: the finished planes here, alone or with neighbours
        numbers = np.array(self.numbers, np.uint64)[plane]
        key = numbers + np.uint64(1)
        if tail < count:
            key = np.where(plane >= self.after, _mix(key, first), key)
            key = np.where(plane > self.after, _mix(key, second), key)
        key = _mix(key, alpha)
        key1, key2, key3, key6 = _mix(key, KEYS)
        plain4, plain8 = _mix(_mix(np.uint64(77), numbers), PLAIN)
        contexts = np.stack([
            key1, _mix(key2, W), _mix(key3, N), _mix(_mix(plain4, W), N),
            _mix(key6, W << 8 | N), _mix(_mix(plain8, W << 16 | N << 8 | NW), NE)])
        slot_start = (CONTEXT_NUMBERS + plane * CONTEXTS) << self.bits
        slot_shift = np.uint64(64 - self.bits)
        node = np.ones(count, np.int64)
        X = np.empty((EVERYTHING, count), np.int64)
        X[-1] = 512
        X[PREDICTIONS + 2] = 0
        sets = np.empty((4, count), np.int64)
        sets_start = SET_START + plane * ALL_SETS
        by_level = level[-1] * 4 + variety
        by_texture = texture * 8 + nearby
        by_ends = level[0] // 2 * 16 + level[-2] // 2

        # ---- eight yes/no questions per sample: 1 means the upper half
        for d in range(8):
            half = 128 >> d
            left = node << (8 - d) & 255
            middle = left + half
            split = middle * 64 - 32
            part = _clip(distribution(split - centre, inverse), lo, hi)
            X[:PREDICTIONS + 2] = logit[_divide(hi - part + 64 << 16, hi - lo + 128)]
            if tail < count:
                i = mass_at + middle[tail:]
                top = mass[i + half]
                X[PREDICTIONS + 2, tail:] = np.where(
                    any_known, logit[_divide(top - mass[i] << 16, top - mass[i - half])], 0)
            hashed = _mix(contexts, node)
            slot = (hashed >> slot_shift).astype(np.int64) + slot_start
            check = hashed.astype(np.uint8)
            n = np.where(slot_check[slot] == check, slot_n[slot], 0)
            p = np.where(n > 0, slot_p[slot], 32768).astype(np.int64)
            X[DENSE:-1:2] = np.where(n > 0, logit[p], 0)
            X[DENSE + 1:-1:2] = (p - 32768) * trust[n] >> 19
            sets[0] = d * 96 + by_level
            sets[1] = d * 64 + by_texture
            sets[2] = d * 32 + _clip((split - blend) * 4 // (width + 12) + 16, 0, 31)
            sets[3] = d * 256 + by_ends
            sets += sets_start
            inputs = X.T.copy()
            z = _clip(np.einsum("sbk,bk->sb", weights.take(sets, 0), inputs) >> 16, -LIMIT, LIMIT)
            chances = squash[(z.sum(0) >> 2) + LIMIT].tolist()
            if decoding:
                bit = np.array(coder.decode(chances))
            else:
                bit = im[at] >> (7 - d) & 1
                coder.encode(bit.tolist(), chances)
            upper = bit == 1
            node = node * 2 + bit
            lo, hi = np.where(upper, part, lo), np.where(upper, hi, part)
            e = ((bit << 16) - squash[z + LIMIT].astype(np.int64)) * (RATE + EARLY_RATE * 64 // (64 + used[sets]))
            change = inputs * e[..., None]
            change += 1 << 24
            change >>= 25
            np.add.at(flat_weights, (sets[..., None] * EVERYTHING + INPUT_NUMBERS).ravel(), change.ravel())
            np.add.at(used, sets, 1)
            slot_p[slot] = _clip(p + ((bit * 65535 - p) * rates[n] >> 16), 1, 65535)
            slot_n[slot] = np.minimum(n + 1, MAX_COUNT)
            slot_check[slot] = check

        # ---- learn from the samples. NumPy 2.5.5 adds wrong numbers if np.add.at has to
        # broadcast its values, hence np.stack.
        v = node & 255
        im[at] = v
        e = np.abs(v * 64 - guess)
        errors[at] = e.T
        np.add.at(self.scale_sum, narrow, e)
        np.add.at(self.scale_n, narrow, 1)
        e = v * 64 - blend
        signed[at] = e
        np.add.at(self.wide_sum, wide, np.stack([np.abs(e)] * 2))
        np.add.at(self.wide_n, wide, 1)
        np.add.at(self.bias_sum, bias, np.stack([e] * 4))
        np.add.at(self.bias_n, bias, 1)
        for total, n, most in ((self.scale_sum, self.scale_n, 400), (self.wide_sum, self.wide_n, 400),
                               (self.bias_sum, self.bias_n, 250)):
            many = np.flatnonzero(n > most)
            if len(many):
                total[many] >>= 1
                n[many] >>= 1
        if tail < count:
            seen[other, v[tail:]] = 1
        self.solver.learn(f, y, row, q, v - start)


def _order(channels: int) -> list[int]:
    """The planes in the order of coding, as numbers in the file; alpha is the last there."""
    colors = 3 if channels >= 3 else 1
    return list(range(colors, channels)) + ([1, 0, 2] if colors == 3 else [0])


def _run(coder: _Coder, samples, w: int, h: int, order: list[int], together: bool) -> None:
    colors = 3 if len(order) >= 3 else 1
    _Planes(coder, samples, w, h, [c if c < colors else 3 for c in order]).run(together)


def encode_planes(planes, below: float = float("inf"), together: bool = True) -> bytes:
    """Code 1 to 4 planes of 8-bit samples (lists of rows, alpha last).

    Gives up with TooLong once the result has ``below`` bytes. ``together`` is false for
    files of the first version.
    """
    a = np.array(planes, dtype=np.int64)
    channels, h, w = a.shape
    order = _order(channels)
    coder = _Coder(None, below)
    _run(coder, np.append(a[order].ravel(), [128, 0]), w, h, order, together)
    coder.out.append((coder.lo >> 24) + 1)
    return bytes(coder.out)


def decode_planes(data: bytes, w: int, h: int, channels: int, together: bool = True) -> list[list[list[int]]]:
    samples = np.full(channels * w * h + 2, 128, np.int64)
    samples[-1] = 0
    coder = _Coder(data)
    order = _order(channels)
    _run(coder, samples, w, h, order, together)
    if coder.pos != len(data) + 3:
        raise JxlError("damaged .mahi file: it has extra bytes")
    return samples[:-2].reshape(channels, h, w)[np.argsort(order)].tolist()
