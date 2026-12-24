"""Adaptive coder for graphics: whole colours, predicted by context mixing.

Each pixel is first compared with a few likely colours (repeats of earlier
content, then the neighbours). If none fits, its channels are coded bit by bit.
Every yes/no question is predicted by many small statistics, one per context,
which two sets of learned weights combine. Encoder and decoder run the same
function and learn the same way, so nothing about the image is sent in advance.

All arithmetic is integer, so files decode alike on every machine.

A file is::

    FF 4E       signature
    1 byte      version (high 4 bits, now 0), then flags: 1 RGB, 2 has alpha,
                4 all pixels are grey, 8 alpha is 255 everywhere
    varint x 2  width - 1 and height - 1, 7 bits per byte, lowest first
    ...         the coded colours, without channels that the flags imply
    4 bytes     CRC-32 of the decoded planes, big-endian
"""

from __future__ import annotations

import zlib
from array import array
from functools import lru_cache

from .bitstream import JxlError
from .decoder import JxlImage
from .headers import MIXED_SIGNATURE

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
LIMIT = 22713          # largest logit, in units of 1/2048
RATE = 200             # learning rate of the weights, in units of 2**-14
START_WEIGHT = 7864    # in units of 2**-16
MAX_COUNT = 250        # statistics adapt at least this slowly
MAX_CANDIDATES = 3
MATCH_BITS = 16
MAX_PIXELS = 1 << 24   # a damaged header must not ask for more
MAX_COLORS = 0.2       # more distinct colours per pixel than this: hardly ever worth trying
MAX_WORK = 2_000_000   # yes/no questions; this many take about two minutes, also to decode
RGB, ALPHA, GREY, OPAQUE = 1, 2, 4, 8
ORDERS = {1: (0,), 2: (1, 0), 3: (1, 0, 2), 4: (3, 1, 0, 2)}  # alpha first, then green


@lru_cache(None)
def _tables():
    """(logit of p / 65536, its inverse, adaptation rates, confidence), integers only."""
    ln = [0, 0]  # in units of 2**-40; ln(n + 1) - ln(n) = 2 atanh(1 / (2n + 1))
    for n in range(1, 65536):
        m = 2 * n + 1
        t = s = (1 << 41) // m
        k = 3
        while t:
            t //= m * m
            s += t // k
            k += 2
        ln.append(ln[n] + s)
    logit = [0] + [(ln[p] - ln[65536 - p] + (1 << 28)) >> 29 for p in range(1, 65536)]
    logit[0] = logit[1]
    squash = []
    p = 1
    for t in range(-LIMIT, LIMIT + 1):
        while p < 65535 and logit[p] < t:
            p += 1
        squash.append(p)
    return (logit, squash, [655360 // (10 * n + 16) for n in range(256)],
            [65536 * 2 * n // (2 * n + 3) for n in range(256)])


def _mix(h: int, v: int) -> int:
    h = ((h ^ v) * GOLDEN) & M64
    return h ^ (h >> 29)


def _bucket(n: int) -> int:
    if n < 4:
        return n
    return 9 if n > 255 else 8 if n > 63 else 7 if n > 31 else 6 if n > 15 else 5 if n > 7 else 4


class _Coder:
    """Binary arithmetic coder plus the mixed prediction of each bit."""

    def __init__(self, pixels: int, data: bytes | None):
        bits = 16
        while bits < 22 and (1 << bits) < pixels * 32:
            bits += 1
        self.shift = 64 - bits
        self.p = array("I", [1 << 21]) * (1 << bits)
        self.check = array("H", [0]) * (1 << bits)
        self.count = bytearray(1 << bits)
        self.weights = [{}, {}]
        self.used = [{}, {}]  # how often each set of weights has learned, up to 4000
        self.curves = {}
        self.data = data
        self.out = bytearray()
        self.lo, self.hi = 0, 0xFFFFFFFF
        self.pos = 4
        self.x = int.from_bytes((data[:4] + bytes(4))[:4], "big") if data is not None else 0

    def code(self, bit: int, contexts, set1: int, set2: int) -> int:
        logit, squash, rates, trust = _tables()
        P, check, count, shift = self.p, self.check, self.count, self.shift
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
            n = count[a]
            if n:
                p = P[a]
                x.append(logit[p >> 6])
                x.append(((p - 2097152) * trust[n]) >> 25)
            else:
                x.append(0)
                x.append(0)
        x.append(614)
        w1 = self.weights[0].get(set1)
        if w1 is None:
            w1 = self.weights[0][set1] = [START_WEIGHT, 0] * len(slots) + [START_WEIGHT]
        w2 = self.weights[1].get(set2)
        if w2 is None:
            w2 = self.weights[1][set2] = [START_WEIGHT, 0] * len(slots) + [START_WEIGHT]
        d = sum(map(int.__mul__, w1, x)) >> 16
        e = sum(map(int.__mul__, w2, x)) >> 16
        t = (d + e) >> 1
        t = -LIMIT if t < -LIMIT else LIMIT if t > LIMIT else t
        p1 = squash[(-LIMIT if d < -LIMIT else LIMIT if d > LIMIT else d) + LIMIT]
        p2 = squash[(-LIMIT if e < -LIMIT else LIMIT if e > LIMIT else e) + LIMIT]
        curve = self.curves.get(set1)
        if curve is None:
            curve = self.curves[set1] = [squash[max(-LIMIT, min(LIMIT, (j - 16) * 1536)) + LIMIT] for j in range(33)]
        u = (t + 24576) * 2 // 3
        j, f = u >> 10, u & 1023
        p = (2 * squash[t + LIMIT] + ((curve[j] * (1024 - f) + curve[j + 1] * f) >> 10)) // 3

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
        used1, used2 = self.used
        n1, n2 = used1.get(set1, 0), used2.get(set2, 0)
        e1 = (goal - p1) * (RATE + RATE * 48 // (16 + n1))  # learn faster at first
        e2 = (goal - p2) * (RATE + RATE * 48 // (16 + n2))
        if n1 < 4000:
            used1[set1] = n1 + 1
        if n2 < 4000:
            used2[set2] = n2 + 1
        w1[:] = [w + ((v * e1 + 16777216) >> 25) for w, v in zip(w1, x)]
        w2[:] = [w + ((v * e2 + 16777216) >> 25) for w, v in zip(w2, x)]
        if bit:
            curve[j] += (65535 - curve[j]) * (1024 - f) // 51200
            curve[j + 1] += (65535 - curve[j + 1]) * f // 51200
            for a in slots:
                n = count[a]
                P[a] += ((4194303 - P[a]) * rates[n]) >> 16
                if n < MAX_COUNT:
                    count[a] = n + 1
        else:
            curve[j] -= curve[j] * (1024 - f) // 51200
            curve[j + 1] -= curve[j + 1] * f // 51200
            for a in slots:
                n = count[a]
                P[a] += (-P[a] * rates[n]) >> 16
                if n < MAX_COUNT:
                    count[a] = n + 1
        return 1 if bit else 0


class _TooLong(Exception):
    pass


def write_mixed(image: JxlImage, below: float = float("inf")) -> bytes | None:
    """The file for ``image``, or None if it would not be shorter than ``below`` bytes."""
    if not can_mix(image):
        raise ValueError("context mixing needs 8-bit grey or RGB, optionally with alpha, up to 2**24 pixels")
    flags, planes = _simplify(image)
    head = MIXED_SIGNATURE + bytes([flags]) + _varint(image.width - 1) + _varint(image.height - 1)
    try:
        body = encode_colors(_pack(planes), image.width, image.height, len(planes), below - len(head) - 4)
    except _TooLong:
        return None
    data = head + body + _checksum(image.planes)
    return data if len(data) < below else None


def read_mixed(data: bytes) -> JxlImage:
    """Decode a file from :func:`write_mixed`."""
    if len(data) < 10 or data[:2] != MIXED_SIGNATURE:
        raise JxlError("truncated .mahi file")
    flags = data[2]
    if flags >> 4:
        raise JxlError("this .mahi file needs a newer version of mahi")
    w, pos = _read_varint(data, 3)
    h, pos = _read_varint(data, pos)
    w, h = w + 1, h + 1
    if w * h > MAX_PIXELS or flags & GREY and not flags & RGB or flags & OPAQUE and not flags & ALPHA:
        raise JxlError("invalid .mahi header")
    colored = 3 if flags & RGB and not flags & GREY else 1
    stored = colored + (flags & (ALPHA | OPAQUE) == ALPHA)
    colors = decode_colors(data[pos:-4], w, h, stored)
    planes = [[[v >> 8 * c & 255 for v in colors[y * w:y * w + w]] for y in range(h)] for c in range(stored)]
    alpha = planes[colored:]
    color = planes[:colored]
    if flags & GREY:
        color = [[row[:] for row in color[0]] for _ in range(3)]
    if flags & OPAQUE:
        alpha = [[[255] * w for _ in range(h)]]
    planes = color + alpha
    if _checksum(planes) != data[-4:]:
        raise JxlError("damaged .mahi file: the checksum does not match")
    return JxlImage(w, h, planes, 8, len(color), bool(alpha), extra_channel_types=[0] * len(alpha))


def can_mix(image: JxlImage) -> bool:
    nc, extra = image.num_color_channels, image.num_channels - image.num_color_channels
    return (image.bits_per_sample == 8 and not image.float_samples and nc in (1, 3) and extra in (0, 1)
            and image.extra_channel_types in ([], [0]) and image.width * image.height <= MAX_PIXELS)


def worth_mixing(image: JxlImage) -> bool:
    """A quick guess whether context mixing may win in reasonable time."""
    if not can_mix(image):
        return False
    _, planes = _simplify(image)
    w, colors = image.width, _pack(planes)
    if len(colors) > MAX_WORK or len(set(colors)) > max(MAX_COLORS * len(colors), 256):
        return False
    new = sum(v != left and v != up and v != before and v != after for v, left, up, before, after in zip(
        colors[w:], colors[w - 1:], colors, [None] + colors, colors[1:]))
    return len(colors) + 8 * len(planes) * new <= MAX_WORK


def _simplify(image: JxlImage):
    """(flags, planes that must be stored)"""
    nc = image.num_color_channels
    color, alpha = image.planes[:nc], image.planes[nc:]
    flags = 0
    if nc == 3:
        flags |= RGB
        if color[0] == color[1] == color[2]:
            flags |= GREY
            color = color[:1]
    if alpha:
        flags |= ALPHA
        if all(v == 255 for row in alpha[0] for v in row):
            flags |= OPAQUE
            alpha = []
    return flags, color + alpha


def _pack(planes) -> list[int]:
    out = [v for row in planes[0] for v in row]
    for c in range(1, len(planes)):
        out = [a | v << 8 * c for a, v in zip(out, (v for row in planes[c] for v in row))]
    return out


def _checksum(planes) -> bytes:
    crc = 0
    for p in planes:
        for row in p:
            crc = zlib.crc32(bytes(row), crc)
    return crc.to_bytes(4, "big")


def _varint(v: int) -> bytes:
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    out.append(v)
    return bytes(out)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    v = 0
    for i in range(4):
        if pos >= len(data):
            break
        v |= (data[pos] & 127) << 7 * i
        pos += 1
        if data[pos - 1] < 128:
            return v, pos
    raise JxlError("invalid .mahi header")


def encode_colors(colors: list[int], w: int, h: int, channels: int, below: float = float("inf")) -> bytes:
    """Code ``colors``, one int per pixel with channel 0 in its lowest byte.

    Gives up with _TooLong once the result has ``below`` bytes.
    """
    coder = _Coder(w * h, None)
    coder.below = below
    _run(coder, list(colors), w, h, channels)
    coder.out.append((coder.lo >> 24) + 1)  # one byte is enough to end inside the interval
    return bytes(coder.out)


def decode_colors(data: bytes, w: int, h: int, channels: int) -> list[int]:
    colors = [0] * (w * h)
    coder = _Coder(w * h, data)
    _run(coder, colors, w, h, channels)
    if coder.pos != len(data) + 3:
        raise JxlError("damaged .mahi file: it has extra bytes")
    return colors


def _run(coder: _Coder, im: list[int], w: int, h: int, channels: int) -> None:
    decoding = coder.data is not None
    code, mix = coder.code, _mix
    tables = [array("i", [-1]) * (1 << MATCH_BITS) for _ in range(3)]
    where, length = [-1] * 3, [0] * 3
    recent = 0
    for y in range(h):
        if not decoding and len(coder.out) >= coder.below:
            raise _TooLong
        for x in range(w):
            at = y * w + x
            fallback = im[at - w] if y else im[at - 1] if x else 0

            def g(dx, dy):
                if y + dy >= 0 and 0 <= x + dx < w:
                    return im[at + dy * w + dx]
                return fallback if dy or not x else im[at - 1]

            W, N, NW, NE, WW, NN = g(-1, 0), g(0, -1), g(-1, -1), g(1, -1), g(-2, 0), g(0, -2)
            near = (W, N, NW, NE, WW, NN, g(2, -1), g(-2, -1), g(1, -2), g(-1, -2), g(-3, 0), g(0, -3))
            key = 1
            for i, v in enumerate(near):
                key = mix(key, v)
                if i == 5:
                    mid = key
            big = mix(mix(key, g(2, -2)), g(-2, -2))
            huge = big
            for i in range(4, 12):
                huge = mix(huge, g(-i, 0))
            for i in range(3, 7):
                huge = mix(mix(huge, g(i, -1)), g(-i, -1))
            same = 1
            for i in range(1, 10):
                same = same * 11 + near.index(near[i])

            repeat, run = [], []
            for m, k in enumerate((mid, big, huge)):
                s = mix(k, m) >> (64 - MATCH_BITS)
                if length[m] and where[m] >= 0:
                    where[m] += 1
                else:
                    where[m] = tables[m][s]
                    length[m] = int(where[m] >= 0)
                tables[m][s] = at
                repeat.append(im[where[m]] if where[m] >= 0 else -1)
                run.append(_bucket(length[m]))
            r0, r1, r2 = repeat
            best = 2 if run[2] else 1 if run[1] else 0
            likely = [repeat[best]] if run[best] >= 5 else []
            candidates = []
            for c in likely + [W, N, r1, r0, NE, NW, WW, NN]:
                if c >= 0 and c not in candidates:
                    candidates.append(c)
                    if len(candidates) == MAX_CANDIDATES:
                        break
            u0, u1, u2 = r0 & M64, r1 & M64, r2 & M64
            wn = mix(mix(103, W), N)
            wn_nw = mix(mix(mix(104, W), N), NW)
            contexts = (
                mix(100, 0), mix(101, W), mix(102, N), wn, wn_nw, mix(mix(mix(mix(105, W), N), NW), NE),
                mix(106, mid), mix(107, big), mix(108, huge), mix(109, same), mix(mix(110, N), NE),
                mix(mix(mix(111, W), WW), N), mix(mix(mix(112, N), NN), W), mix(mix(113, u1), run[1]),
                mix(mix(114, u0), run[0]), mix(mix(115, u2), run[2]), mix(mix(mix(116, repeat[best] & M64), W), N),
                mix(117, x), mix(mix(118, same), run[1] * 16 + run[0]), mix(mix(119, run[2] * 16 + run[1]), recent))
            edges = (W == N) | (N == NW) << 1 | (N == NE) << 2 | (W == WW) << 3

            v = im[at]
            for j, c in enumerate(candidates):
                agree = (c == r0) | (c == r1) << 1 | (c == r2) << 2
                q = 1000003 + j * 8 + agree
                if code(c == v, [mix(k, q) for k in contexts], j * 8 + agree, j * 160 + edges * 10 + run[best]):
                    v = c
                    recent = (recent << 2 | (j > 0)) & 255
                    break
            else:
                v = _new_color(code, None if decoding else v, channels, near, mid, u0, u1)
                recent = (recent << 2 | 2) & 255
            im[at] = v
            for m in range(3):
                length[m] = min(length[m] + 1, 65535) if where[m] >= 0 and repeat[m] == v else 0


def _new_color(code, v, channels: int, near, mid: int, r0: int, r1: int) -> int:
    """Code a colour that is none of the candidates, one channel after the other."""
    mix = _mix
    W, N, NW, NE, WW = near[:5]
    pairs = ((W, N), (W, NE), (N, WW))
    got = off = before = 0
    first = None
    for o, c in enumerate(ORDERS[channels]):
        sh = 8 * c
        wv, nv, ne = W >> sh & 255, N >> sh & 255, NE >> sh & 255
        grad = min(255, max(0, wv + nv - (NW >> sh & 255)))
        moved = min(255, max(0, grad + off))
        expect = [wv, nv, grad, moved, before, (wv + nv + 1) >> 1]
        if channels > 1:
            if first is None:
                expect += [ne, WW >> sh & 255, (3 * wv + ne + 2) >> 2]
            else:  # antialiased edges: as far between two neighbours as the first channel
                v0 = got >> first & 255
                for a, b in pairs:
                    a0, b0, a1, b1 = a >> first & 255, b >> first & 255, a >> sh & 255, b >> sh & 255
                    if a0 != b0:
                        num, den = (v0 - a0) * (b1 - a1), b0 - a0
                        if den < 0:
                            num, den = -num, -den
                        e = a1 + (2 * num + den) // (2 * den)
                    else:
                        e = a1 + v0 - a0
                    expect.append(min(255, max(0, e)))
        seen = mix(o + 1, got)
        sw, sn = mix(mix(7010, seen), W), mix(mix(7012, seen), N)
        exact = [
            mix(7001, seen), mix(mix(7002, seen), W), mix(mix(7003, seen), N), mix(mix(7004, o), moved),
            mix(mix(mix(7005, o), wv), nv), mix(mix(7006, seen), mid), mix(mix(mix(7007, o), moved >> 2), before >> 3),
            mix(7008, o), mix(sw, N), mix(mix(mix(7011, seen), W), WW), mix(sn, NE), mix(mix(7013, seen), NE),
            mix(mix(mix(7014, seen), NW), mix(W, N)), mix(mix(mix(7015, seen), r0), r1),
            mix(mix(mix(7016, seen), moved >> 3), abs(wv - nv) >> 4),
            mix(mix(mix(7017, seen), wv >> 4), mix(nv >> 4, ne >> 4))]
        agrees = [1] * len(expect)
        node = 1
        for b in range(7, -1, -1):
            place = o * 8 + b
            contexts = [mix(mix(k, node), 1) for k in exact]
            summary = 0
            for i, e in enumerate(expect):
                eb = e >> b & 1
                contexts.append(mix(mix(mix(8000 + i, place), agrees[i] * 2 + eb), 1))
                if i < 4 and agrees[i]:
                    summary |= (1 + eb) << 2 * i
            contexts.append(mix(mix(mix(8100, place), summary), 1))
            middle = (node << (b + 1) & 255) + (1 << b)
            for i, e in enumerate(expect):
                if i in (4, 5):
                    continue
                d = e - middle
                q = abs(d)
                z = (q if q < 4 else 4 + (q >> 1 & 1) if q < 8 else 6 + (q >> 2 & 1) if q < 16
                     else 8 + (q >> 3 & 1) if q < 32 else 10 + (q >> 6))
                contexts.append(mix(mix(mix(8200 + i, place), z + 32 if d < 0 else z), 1))
            which = agrees[0] | agrees[1] << 1 | agrees[2] << 2 | agrees[3] << 3
            bit = code(0 if v is None else v >> (sh + b) & 1, contexts, 512 + place, 2048 + place * 16 + which)
            for i, e in enumerate(expect):
                if e >> b & 1 != bit:
                    agrees[i] = 0
            node = node * 2 + bit
        before = node & 255
        got |= before << sh
        off = before - grad
        if first is None:
            first = sh
    return got
