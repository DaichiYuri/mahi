"""Adaptive coder for graphics: whole colours, predicted by context mixing.

Three kinds of questions code the pixels, from cheap to costly:

* Where content repeats, or all neighbours are equal: does a whole stretch of the
  row continue like that? If not, where does it break?
* Is the pixel one of a few likely colours: a repeat, a neighbour, or what last
  followed the same neighbours?
* If not, its channels are coded bit by bit, after asking if it is the colour last
  seen with the same first channels.

Every yes/no question is predicted by many small statistics, one per context. For the
bits of a channel, simple formulas such as left + above - above left also predict its
value; a histogram of how far off each formula was so far says how likely each bit is.
(That idea is from paq8px.) Two or three sets of learned weights combine all of these.
Encoder and decoder run the same function and learn the same way. All arithmetic is
integer, so files decode alike everywhere.
"""

from __future__ import annotations

from array import array
from functools import lru_cache
from operator import mul
from struct import Struct

from .bitstream import JxlError
from .mixing import GOLDEN, LIMIT, M64, TooLong, _mix, _tables

try:
    from math import sumprod as _dot  # since Python 3.12, several times faster
except ImportError:
    def _dot(a, b):
        return sum(map(mul, a, b))

RATE, EARLY_RATE = 250, 12000  # learning rates of the weights
SMALL_ERROR = 900      # weights do not change for errors below this, of 65536
MAX_COUNT = 250        # statistics adapt at least this slowly
CANDIDATES = 3         # and one more: what followed the same neighbours
MIN_REPEAT = 8         # a repeat must have held for this long to ask for a stretch
UNLIKELY = 9830        # candidates less likely than this (of 65536) are not asked
RARELY = 31457         # the same for the colour last seen with the same first channels
MAX_BIN = 20           # histograms are halved when a bin has more than this
ORDERS = {1: (0,), 2: (1, 0), 3: (1, 0, 2), 4: (3, 1, 0, 2)}  # alpha first, then green

# Kinds of questions, and the weights that new weight sets start with, in units of
# 2**-16: one per context, one per histogram, and one for the constant.
ASK, SPAN, BREAK, FIRST, WHOLE, SECOND, LATER = range(7)
START = (
    (5400, 2800, 16600, 31200, 8900, 16700, 10700, 15300, 7600, 3200, 11800, 10600, 14800),
    (9300, 16900, 17400, 15200, 5100, 15000, 15300, 10700),
    (23600, 9100, 23200, 3200),
    (3100, 6500, 17500, 16100, 11200, 10700, 11500, 7800, 4800, 4800, 10800, 8900, 5500, 3500, 2300, 7900, 4300,
     7100, 4600, 3100, 4700, 4000, 4300, 6000, 7400, 5100, 4200, 6100),
    (13500, 16900, 9800, 15700, 12500, 11000, 5800, 11300, 15900, 10600),
    (-1900, 21600, 6300, 10900, 3400, 14000, 8500, 3500, 5800, 9500, 12600, 9900, 2200, 2800, 4200, 4900, 7600,
     7600, 2800, 5300, 4200, 4500, 6500, 4100, 2500, 2300, 4900, 7800, 6400, 10300, 5900, 4300, 6900),
    (-2300, 20700, 12800, 13300, 2600, 13900, 7100, 1900, 11100, 7800, 10100, 9700, 400, 2100, 2600, 4600, 5200,
     6500, 2500, 4900, 4000, 3600, 5700, 3600, 9000, 4900, 9400, 7700, 7200, 8100, 7200, 6200, 12300, 12200,
     7500, 7800),
)
LOW, HIGH = 0x7F7F7F7F, 0x80808080  # to calculate with the bytes of a colour at once


def encode_colors(colors: list[int], w: int, h: int, channels: int, below: float = float("inf")) -> bytes:
    """Code ``colors``, one int per pixel with channel 0 in its lowest byte.

    Gives up with TooLong once the result has ``below`` bytes.
    """
    coder = _Coder(w * h, None, START)
    _Model(coder, array("q", colors), w, h, channels).run(below)
    coder.out.append((coder.lo >> 24) + 1)  # one byte is enough to end inside the interval
    return bytes(coder.out)


def decode_colors(data: bytes, w: int, h: int, channels: int, model=None, start=START) -> list[int]:
    """``model`` and ``start`` are given for files of an earlier version."""
    coder = _Coder(w * h, data, start)
    colors = array("q", [0]) * (w * h)
    (model or _Model)(coder, colors, w, h, channels).run()
    if coder.pos != len(data) + 3:
        raise JxlError("damaged .mahi file: it has extra bytes")
    return colors.tolist()


def _hash(h: int, *values: int) -> int:
    for v in values:
        h = _mix(h, v)
    return h


@lru_cache(1 << 16)
def _small(a: int, b: int, c: int) -> int:
    return _hash(a, b, c)


def _bucket(n: int) -> int:
    if n < 4:
        return n
    return 9 if n > 255 else 8 if n > 63 else 7 if n > 31 else 6 if n > 15 else 5 if n > 7 else 4


def _clip(v: int) -> int:
    return 0 if v < 0 else 255 if v > 255 else v


def _between(a0: int, b0: int, a1: int, b1: int, v0: int) -> int:
    """As far from a1 to b1 as v0 is from a0 to b0: right for antialiased edges."""
    if a0 == b0:
        return _clip(a1 + v0 - a0)
    num, den = (v0 - a0) * (b1 - a1), b0 - a0
    if den < 0:
        num, den = -num, -den
    return _clip(a1 + (2 * num + den) // (2 * den))


def _distance(d: int) -> int:
    """A coarse class for a signed distance."""
    q = abs(d)
    z = (q if q < 4 else 4 + (q >> 1 & 1) if q < 8 else 6 + (q >> 2 & 1) if q < 16
         else 8 + (q >> 3 & 1) if q < 32 else 10 + (q >> 6))
    return z + 32 if d < 0 else z


def _minus(a: int, b: int) -> int:
    """a - b in each of four bytes."""
    return ((a | HIGH) - (b & LOW)) ^ ((a ^ ~b) & HIGH)


def _plus(a: int, b: int) -> int:
    return ((a & LOW) + (b & LOW)) ^ ((a ^ b) & HIGH)


@lru_cache(1 << 16)
def _largest(d: int) -> int:
    """A class for the largest of four differences."""
    return _bucket(max(min(v, 256 - v) for v in d.to_bytes(4, "big")))


class _Lanes:
    """Learning for ``n`` weights at once: 64 bits of one large integer for each."""

    def __init__(self, n: int):
        ones = sum(1 << 64 * i for i in range(n))
        self.size, self.struct = 8 * n, Struct(f"<{n}q")
        self.signs = ones << 63
        self.round = ones * ((1 << 62) + (1 << 24))  # makes all lanes positive, and rounds
        self.mask = ones * ((1 << 39) - 1)
        self.excess = ones << 37                     # what is left of 1 << 62 after the shift

    def pack(self, values) -> int:
        """The sum of values[i] << 64 * i."""
        return (int.from_bytes(self.struct.pack(*values), "little") ^ self.signs) - self.signs

    def learn(self, weights: list, inputs: int, rate: int) -> None:
        """Add inputs * rate / 2**25 to ``weights``: (the numbers, how often used, packed)."""
        new = weights[2] + ((inputs * rate + self.round >> 25) & self.mask) - self.excess
        weights[2] = new
        weights[0] = self.struct.unpack((new + self.signs ^ self.signs).to_bytes(self.size, "little"))


class _Coder:
    """Binary arithmetic coder plus the mixed prediction of each bit."""

    def __init__(self, pixels: int, data: bytes | None, start):
        self.start = start
        bits = 16
        while bits < 22 and (1 << bits) < pixels * 32:
            bits += 1
        self.shift = 64 - bits
        # Statistics: a probability of 22 bits, then 8 bits that count how often it was used.
        # One number is faster than two, and up to 30 bits are faster than more.
        self.p = array("I", [1 << 21]) * (1 << bits)
        self.count = bytearray(1 << bits)
        self.check = array("H", [0]) * (1 << bits)
        self.lanes = [_Lanes(len(w)) for w in start]
        self.sets1, self.sets2, self.sets3 = {}, {}, {}  # number -> [weights, how often used, packed weights]
        self.curves = {}
        self.data = data
        self.out = bytearray()
        self.lo, self.hi = 0, 0xFFFFFFFF
        self.pos = 4
        self.x = int.from_bytes((data[:4] + bytes(4))[:4], "big") if data is not None else 0
        self.logit, self.squash, self.rates, _ = _tables()

    def _new_set(self, kind: int) -> list:
        return [self.start[kind], 0, self.lanes[kind].pack(self.start[kind])]

    def code(self, bit, contexts, kind: int, set1: int, set2: int, more=(), set3: int = -1) -> int:
        """Encode ``bit``, or decode and return it.

        ``contexts``: one hash each. ``more``: further predictions, as logits.
        """
        logit, squash, rates = self.logit, self.squash, self.rates
        P, count, check, shift = self.p, self.count, self.check, self.shift
        slots, x = [], []
        for h in contexts:
            a = h >> shift
            c = h & 0xFFFF
            if check[a] != c or not count[a]:
                b = a ^ 1
                if (check[b] == c and count[b]) or count[b] < count[a]:
                    a = b
                if check[a] != c or not count[a]:
                    check[a] = c
                    P[a] = 1 << 21
                    count[a] = 0
            slots.append(a)
            x.append(logit[P[a] >> 6])
        x += more
        x.append(614)
        s1, s2 = self.sets1.get(set1), self.sets2.get(set2)
        if s1 is None:
            s1 = self.sets1[set1] = self._new_set(kind)
            self.curves[set1] = [squash[max(-LIMIT, min(LIMIT, (j - 16) * 1536)) + LIMIT] for j in range(33)]
        if s2 is None:
            s2 = self.sets2[set2] = self._new_set(kind)
        w1, n1, _ = s1
        w2, n2, _ = s2
        d = _dot(w1, x) >> 16
        e = _dot(w2, x) >> 16
        if set3 < 0:
            t = (d + e) >> 1
        else:
            s3 = self.sets3.get(set3)
            if s3 is None:
                s3 = self.sets3[set3] = self._new_set(kind)
            w3, n3, _ = s3
            t = _dot(w3, x) >> 16
            p3 = squash[(-LIMIT if t < -LIMIT else LIMIT if t > LIMIT else t) + LIMIT]
            t = (d + e + t) // 3
        t = -LIMIT if t < -LIMIT else LIMIT if t > LIMIT else t
        p1 = squash[(-LIMIT if d < -LIMIT else LIMIT if d > LIMIT else d) + LIMIT]
        p2 = squash[(-LIMIT if e < -LIMIT else LIMIT if e > LIMIT else e) + LIMIT]
        curve = self.curves[set1]
        u = (t + 24576) * 2 // 3
        j, f = u >> 10, u & 1023
        p = (squash[t + LIMIT] + ((curve[j] * (1024 - f) + curve[j + 1] * f) >> 10)) >> 1
        p = 1 if p < 1 else 65535 if p > 65535 else p

        mid = self.lo + (((self.hi - self.lo) * p) >> 16)
        if self.data is not None:
            bit = self.x <= mid
        if bit:
            self.hi = mid
        else:
            self.lo = mid + 1
        while not (self.lo ^ self.hi) >> 24:
            if self.data is None:
                self.out.append(self.hi >> 24)
            else:
                self.x = (self.x << 8 | (self.data[self.pos] if self.pos < len(self.data) else 0)) & 0xFFFFFFFF
                self.pos += 1
                if self.pos > len(self.data) + 3:  # the encoder ends 3 bytes early
                    raise JxlError("truncated .mahi file")
            self.lo = self.lo << 8 & 0xFFFFFFFF
            self.hi = (self.hi << 8 | 255) & 0xFFFFFFFF

        goal = 65536 if bit else 0
        lanes, packed = self.lanes[kind], 0
        if n1 < 4000:
            s1[1] = n1 + 1
        if n2 < 4000:
            s2[1] = n2 + 1
        e = goal - p1
        if not -SMALL_ERROR <= e <= SMALL_ERROR:
            e *= RATE + EARLY_RATE // (16 + n1)
            packed = packed or lanes.pack(x)
            lanes.learn(s1, packed, e)
        e = goal - p2
        if not -SMALL_ERROR <= e <= SMALL_ERROR:
            e *= RATE + EARLY_RATE // (16 + n2)
            packed = packed or lanes.pack(x)
            lanes.learn(s2, packed, e)
        if set3 >= 0:
            if n3 < 4000:
                s3[1] = n3 + 1
            e = goal - p3
            if not -SMALL_ERROR <= e <= SMALL_ERROR:
                e *= RATE + EARLY_RATE // (16 + n3)
                packed = packed or lanes.pack(x)
                lanes.learn(s3, packed, e)
        if bit:
            curve[j] += (65535 - curve[j]) * (1024 - f) // 51200
            curve[j + 1] += (65535 - curve[j + 1]) * f // 51200
            goal = 4194303
        else:
            curve[j] -= curve[j] * (1024 - f) // 51200
            curve[j + 1] -= curve[j + 1] * f // 51200
        for a in slots:
            n = count[a]
            v = P[a]
            P[a] = v + ((goal - v) * rates[n] >> 16)
            if n < MAX_COUNT:
                count[a] = n + 1
        return 1 if bit else 0


class _Model:
    """Turns an image into questions. Fills in ``im`` when ``coder`` decodes."""

    def __init__(self, coder: _Coder, im: array, w: int, h: int, channels: int):
        self.coder, self.code = coder, coder.code
        self.decoding = coder.data is not None
        self.im, self.w, self.h, self.order = im, w, h, ORDERS[channels]
        self.spans = 0  # which of the last 8 stretches broke
        # Colours last seen with the same first channels: after the same left pixel, and
        # anywhere. How often that held, and how likely it is to help.
        self.full, self.good = ({}, {}), ({}, {})
        self.errors = {}  # histograms of the errors of the formulas
        self.whole = [[32768, 32768] for _ in range(4)]

    def run(self, below: float = float("inf")) -> None:
        im, w, code, out = self.im, self.w, self.code, self.coder.out
        size = w * self.h
        places = ({}, {})  # where the last 6 and 14 neighbours were seen
        where, length = [-1, -1], [0, 0]  # what the repeat predictors read, how long they were right
        after = {}         # the colour that last followed the same three neighbours
        chance = [[32768] * 4 for _ in range(10)]  # how often each source of candidates is right
        recent = 0
        broken = -1        # the colour a stretch would have continued with, but did not
        at = 0
        while at < size:
            if len(out) >= below:
                raise TooLong
            y, x = divmod(at, w)
            near, corners = self._look(at, x, y)
            W, N, NW, NE, WW, NN = near[:6]
            mid = _hash(1, W, N, NW, NE, WW, NN)
            big = _hash(mid, *near[6:], *corners)
            r, run = [], []
            for m, key in enumerate((mid, big)):
                s = _mix(key, m) >> 48
                if length[m] and where[m] >= 0:
                    where[m] += 1
                else:
                    where[m] = places[m].get(s, -1)
                    length[m] = int(where[m] >= 0)
                places[m][s] = at
                r.append(im[where[m]] if where[m] >= 0 else -1)
                run.append(_bucket(length[m]))
            best = 1 if run[1] else 0

            if broken < 0:
                source = (where[best] if length[best] >= MIN_REPEAT
                          else at - 1 if x and y and W == N == NW == NE else -1)
                long = self._stretch(source, at, x, y)
                if long >= 2:
                    same, whole = self._span(source, at, x, y, long, run[best], mid, big)
                    if not whole:
                        broken = im[source + same]
                    if same:
                        for m in 0, 1:
                            if where[m] == source and length[m]:
                                where[m] += same - 1
                                length[m] = min(65535, length[m] + same)
                            else:
                                length[m] = 0
                        recent = 0
                        at += same
                        continue

            # ---- is it a likely colour?
            v = im[at]
            follows = _hash(4, W, N, NE) >> 48
            candidates, sources = [], []
            for i, c in enumerate((r[best] if run[best] >= 5 else -1, W, N, r[1], r[0], NE, NW, WW, NN)):
                if c >= 0 and c != broken and c not in candidates:
                    candidates.append(c)
                    sources.append(i)
                    if len(candidates) == CANDIDATES:
                        break
            c = after.get(follows, -1)
            if c >= 0 and c != broken and c not in candidates:
                candidates.append(c)
                sources.append(9)
            pattern = 1
            for i in range(1, 10):
                pattern = pattern * 11 + near.index(near[i])
            surroundings = self._surroundings(near, r, run, best, pattern, x, recent)
            edges = ((W == N) | (N == NW) << 1 | (N == NE) << 2 | (W == WW) << 3) * 10 + run[best]
            wrong = [broken] if broken >= 0 else []
            hit, last = False, 0
            for j, c in enumerate(candidates):
                last = j
                if j and chance[sources[j]][recent & 3] <= UNLIKELY:
                    continue
                i = 3 if sources[j] == 9 else j
                which = i * 4 + ((c == r[0]) | (c == r[1]) << 1)
                if self._ask(c, v, surroundings, i, which, i * 160 + edges):
                    hit, v = True, c
                    break
                wrong.append(c)
            if not hit:
                v = self._new_color(None if self.decoding else v, near, r, x, wrong)
                self._remember(v, W)

            im[at] = v
            broken = -1
            for c, s in zip(candidates[:last + 1], sources):
                a = chance[s]
                a[recent & 3] += ((65535 if c == v else 0) - a[recent & 3]) >> 5
            recent = (recent << 2 | (int(last > 0) if hit else 2)) & 255
            if v != W and v != N:
                after[follows] = v
            for m in 0, 1:
                length[m] = min(65535, length[m] + 1) if where[m] >= 0 and r[m] == v else 0
            at += 1

    def _surroundings(self, near, r, run, best: int, pattern: int, x: int, recent: int):
        """What the questions about all candidates for a pixel have in common."""
        W, N, NW, NE, WW = near[:5]
        across, down, ahead = _minus(W, WW), _minus(W, NW), _minus(NE, N)
        contexts = (
            _mix(101, W), _mix(102, N), _hash(105, W, N, NW, NE), _mix(109, pattern),
            _hash(114, r[0] & M64, run[0]), _hash(116, r[best] & M64, W, N), _mix(117, x),
            _hash(119, run[1], recent), _hash(133, across, _minus(N, NW), down, ahead), _mix(135, ahead))
        return contexts, _plus(down, N), _plus(across, W), pattern, _largest(down)

    def _ask(self, c: int, v: int, surroundings, i: int, which: int, set2: int) -> int:
        """Is the pixel ``v`` the candidate ``c``?"""
        contexts, gradient, line, pattern, steep = surroundings
        off = _minus(c, gradient)
        contexts = [_mix(k, which) for k in contexts]
        contexts += _hash(141, off, pattern, which), _hash(144, off, _minus(c, line), which)
        return self.code(c == v, contexts, ASK, which, set2, (), (i * 10 + _largest(off)) * 10 + steep)

    def _look(self, at: int, x: int, y: int):
        """The 12 nearest pixels, and two more. Outside the image a neighbour is repeated."""
        im, w = self.im, self.w
        if y > 2 and 2 < x < w - 2:
            a, b = at - w, at - 2 * w
            return ((im[at - 1], im[a], im[a - 1], im[a + 1], im[at - 2], im[b], im[a + 2], im[a - 2], im[b + 1],
                     im[b - 1], im[at - 3], im[b - w]), (im[b + 2], im[b - 2]))
        instead = im[at - w] if y else im[at - 1] if x else 0

        def g(dx, dy):
            if y + dy >= 0 and 0 <= x + dx < w:
                return im[at + dy * w + dx]
            return instead if dy or not x else im[at - 1]
        return ((g(-1, 0), g(0, -1), g(-1, -1), g(1, -1), g(-2, 0), g(0, -2), g(2, -1), g(-2, -1), g(1, -2),
                 g(-1, -2), g(-3, 0), g(0, -3)), (g(2, -2), g(-2, -2)))

    def _stretch(self, source: int, at: int, x: int, y: int) -> int:
        """For how many pixels copying from ``source`` looks right, judged by the row above."""
        im, w = self.im, self.w
        if source < 0:
            return 0
        if not y:
            return w - x
        n = 0
        if source >= w:
            shift = source - at
            for i in range(at + 1 - w, at - x):  # the rest of the row above
                if im[i] != im[i + shift]:
                    return n
                n += 1
            n += 1
        return n

    def _span(self, source: int, at: int, x: int, y: int, long: int, run: int, mid: int, big: int):
        """Code how many of ``long`` pixels equal those from ``source`` on, and copy them.

        Returns (that number, whether it is all)."""
        im, code = self.im, self.code
        same = 0
        if not self.decoding:
            while same < long and im[at + same] == im[source + same]:
                same += 1
        size, flat, c = _bucket(long), int(source == at - 1), im[source]
        whole = code(same == long, [
            _mix(300, run * 16 + size), _hash(301, c, size), _mix(302, self.spans * 2 + flat),
            _hash(303, c, flat, im[at + long - self.w] if y and x + long < self.w else 0),
            _mix(304, flat * 16 + size), _hash(305, big, long), _mix(306, mid)],
            SPAN, 64 + flat, 1152 + size * 10 + run)
        if whole:
            same = long
        else:
            bits, node, k = (long - 1).bit_length(), 1, 0
            for b in range(bits - 1, -1, -1):
                bit = 0
                if k | 1 << b < long:
                    z = bits * 1024 + (node if node < 1024 else 0)
                    bit = code(same >> b & 1, [_mix(310, z), _mix(311, bits * 32 + b), _hash(312, c, z)],
                               BREAK, 66, 1252 + b)
                k |= bit << b
                node = node * 2 + bit
            same = k
        self.spans = (self.spans << 1 | (not whole)) & 255
        if self.decoding:
            for i in range(same):  # the two may overlap
                im[at + i] = im[source + i]
        return same, whole

    def _remember(self, v: int, left: int) -> None:
        """Note the colour ``v`` under its first 1, 2, ... channels."""
        mask = 0
        for o in range(1, len(self.order)):
            mask |= 255 << 8 * self.order[o - 1]
            for q, k in enumerate((_hash(9, o, v & mask, left) >> 48, _hash(8, o, v & mask) >> 48)):
                full, good = self.full[q], self.good[q]
                if full.get(k, -1) == v:
                    good[k] = min(15, good[k] + 1)
                else:
                    good[k] = good.get(k, 0) >> 2
                    full[k] = v

    def _known_color(self, v, o: int, got: int, mask: int, near, r, wrong) -> int:
        """Ask if the pixel has the colour last seen with these first channels. -1: no."""
        W, N, NW, NE, WW, NN = near[:6]
        keys = _hash(9, o, got, W) >> 48, _hash(8, o, got) >> 48
        known = self.full[0].get(keys[0], -1), self.full[1].get(keys[1], -1)
        for q, g in enumerate(known):
            if g < 0 or g & mask != got or q and g == known[0] or g in wrong:
                continue
            p = self.whole[o][q]
            if p <= RARELY:
                self.whole[o][q] = p + ((32768 - p) >> 7)
                continue
            i, n = o * 2 + q, (self.good[0].get(keys[0], 0), self.good[1].get(keys[1], 0))
            like = ((g == r[0]) | (g == r[1]) << 1 | (g == NE) << 2 | (g == NW) << 3 | (g == WW) << 4
                    | (g == NN) << 5)
            yes = self.code(g == v, [
                _mix(320, i), _hash(321, g, q), _hash(322, g, W), _hash(323, g, N), _hash(325, q, got),
                _hash(326, i, n[0] * 16 + n[1] + (known[0] == known[1]) * 256), _hash(327, i, n[q], like),
                _hash(328, g, W, N), _hash(329, g, r[0] & M64, NE)],
                WHOLE, 68 + i, 1290 + o * 32 + q * 16 + n[q])
            self.whole[o][q] = p + (65535 - p) // 24 if yes else p - p // 24
            if yes:
                return g
            wrong.append(g)
        return -1

    def _new_color(self, v, near, r, x: int, wrong: list[int]) -> int:
        """Code a colour that is none of ``wrong``, one channel after the other."""
        code = self.code
        W, N, NW, NE, WW, NN, NEE, NWW, NNE, _, WWW, NNN = near
        logit = self.coder.logit
        got = mask = first = last = last2 = off = before = 0
        for o, channel in enumerate(self.order):
            sh = 8 * channel
            if o:
                known = self._known_color(v, o, got, mask, near, r, wrong)
                if known >= 0:
                    return known
            w, n, nw, ne, ww, nn = [c >> sh & 255 for c in near[:6]]
            nee, nww, nne, www, nnn = [c >> sh & 255 for c in (NEE, NWW, NNE, WWW, NNN)]
            gradient = _clip(w + n - nw)
            moved = _clip(gradient + off)
            # Contexts: exact ones, that the bits so far are added to; does a guess fit so far,
            # and which bit does it expect; how far a guess is from the middle of what is left.
            if not o:
                exact = [
                    _mix(7008, 0), _mix(7007, gradient >> 2), _hash(7011, W, WW), _hash(7020, N, NN),
                    _hash(7023, NE, NEE),
                    _mix(7021, sum((c >> sh & 255) >> 6 << 2 * i for i, c in enumerate(near[:10]))),
                    _mix(7022, (w - nw + 256) >> 4 | (n - nw + 256) >> 4 << 6 | (ne - n + 256) >> 4 << 12 | w >> 5 << 18),
                    _mix(7027, n >> 4 | nn >> 4 << 4 | w >> 4 << 8 | ww >> 4 << 12), _mix(7031, x)]
                fits = ((8009, _clip(2 * n - nn)), (8010, _clip(2 * w - ww)))
                fars = ((8206, _clip(n + ne - nne)),)
                formulas = (
                    w, n, w + n - nw, n + ne - nne, 2 * w - ww, 2 * n - nn, (w + ne) >> 1, w + ne - n, ne,
                    (w + nee) >> 1, 3 * w - 3 * ww + www, 3 * n - 3 * nn + nnn, (2 * w + 2 * n + ne - nw + 2) >> 2,
                    nw + w - nww)
            else:
                seen = _mix(o + 1, got)
                v0 = got >> first & 255
                fw, fn, fe, fww = [c >> first & 255 for c in (W, N, NE, WW)]
                edge = _between(fw, fe, w, ne, v0)
                exact = [
                    _mix(7008, o), _mix(7001, seen), _hash(7007, o, moved >> 2, before >> 3),
                    _hash(7015, seen, r[0] & M64, r[1] & M64), _hash(9018, o, (3 * w + 3 * n - 2 * nw + ne + 512) >> 4),
                    _hash(7003, seen, N),
                    _hash(7024, seen, w >> 5 | n >> 5 << 3 | nw >> 5 << 6 | ne >> 5 << 9 | ww >> 5 << 12 | nn >> 5 << 15)]
                fits = ((8004, before),)
                fars = ((8200, _between(fw, fn, w, n, v0)), (8201, edge), (8202, _between(fn, fww, n, ww, v0)))
                # The same formulas for the channel before, whose value is known here.
                w1, n1, ne1, ww1, nn1, nne1 = [c >> last & 255 for c in (W, N, NE, WW, NN, NNE)]
                formulas = [
                    w, n, w + n - nw, n + ne - nne, 2 * w - ww, 2 * n - nn, (w + ne) >> 1, w + ne - n,
                    nw, ne, (w + nee) >> 1, (2 * w + 2 * n + ne - nw + 2) >> 2,
                    before, before + n - n1, before + ne - ne1,
                    before + 2 * w - ww - 2 * w1 + ww1, before + 2 * n - nn - 2 * n1 + nn1, edge,
                    before + w + ne - n - w1 - ne1 + n1, before + n + ne - nne - n1 - ne1 + nne1]
                if o > 1:
                    v2, w2, n2 = [c >> last2 & 255 for c in (got, W, N)]
                    formulas += v2 + w - w2, v2 + n - n2, v2 + w + n - nw - w2 - n2 + (NW >> last2 & 255)
            spread = _bucket(max(w, n, nw, ne) - min(w, n, nw, ne))
            errors, counts = [], []
            for i, e in enumerate(formulas):
                k = (o * 32 + i) * 10 + spread
                h = self.errors.get(k)
                if h is None:
                    h = self.errors[k] = [0] * 513  # 256 counts, the same again, and their sum
                e &= 255
                errors.append((h, e))
                counts.append(h[256 - e:512 - e])  # by value instead of by error
            totals = [h[512] for h, _ in errors]
            slopes = (w > n) | (w > nw) << 1 | (n > nw) << 2 | (n > ne) << 3 | (w > ww) << 4 | (n > nn) << 5
            guesses = w, n, gradient, moved
            right = [1, 1, 1, 1]  # which guesses and fits agree with all bits so far
            fit = [1] * len(fits)
            node = 1
            for b in range(7, -1, -1):
                place = o * 8 + b
                summary = 0
                for i in 0, 1, 2, 3:
                    if right[i]:
                        summary |= (1 + (guesses[i] >> b & 1)) << 2 * i
                middle = (node << (b + 1) & 255) + (1 << b)
                contexts = [(h := (k ^ node) * GOLDEN & M64) ^ h >> 29 for k in exact]  # _mix, but faster
                contexts.append(_small(8100, place, summary))
                for i, (k, e) in enumerate(fits):
                    contexts.append(_small(k, place, fit[i] * 2 + (e >> b & 1)))
                for k, e in fars:
                    contexts.append(_small(k, place, _distance(e - middle)))
                # How often was the value so far off that the bit is 1? Only values with the known bits count.
                start = middle
                end = middle + (1 << b)
                above = [sum(c[start:end]) for c in counts] if b else [c[start] for c in counts]
                more = [logit[(i + 1 << 16) // (j + 2)] for i, j in zip(above, totals)]
                part = 0 if b == 7 else 1 if b == 6 else 2 if b > 2 else 3
                bit = code(None if v is None else v >> (sh + b) & 1, contexts, (FIRST, SECOND, LATER, LATER)[o],
                           32 + place, 2000 + slopes * 16 + o * 4 + part, more)
                totals = above if bit else [i - j for i, j in zip(totals, above)]
                for i in 0, 1, 2, 3:
                    if guesses[i] >> b & 1 != bit:
                        right[i] = 0
                for i, (k, e) in enumerate(fits):
                    if e >> b & 1 != bit:
                        fit[i] = 0
                node = node * 2 + bit
            before = node & 255
            for h, e in errors:
                i = before - e & 255
                h[i] += 1
                h[i + 256] += 1
                h[512] += 1
                if h[i] > MAX_BIN:
                    half = [k >> 1 for k in h[:256]]
                    h[:] = half + half + [sum(half)]
            got |= before << sh
            mask |= 255 << sh
            off = before - gradient
            if not o:
                first = sh
            last, last2 = sh, last
        return got
