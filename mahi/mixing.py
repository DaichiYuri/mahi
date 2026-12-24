"""Adaptive coder for graphics: whole colours, predicted by context mixing.

Each pixel is first compared with a few likely colours (repeats of earlier
content, then the neighbours). If none fits, its channels are coded bit by bit.
Every yes/no question is predicted by many small statistics, one per context,
which two sets of learned weights combine. Encoder and decoder run the same
function and learn the same way, so nothing about the image is sent in advance.

All arithmetic is integer, so files decode alike on every machine.

A file is::

    FF 4E       signature
    1 byte      high 4 bits: 0 coded as graphics (this file), 1 as a photo (photo.py);
                then flags: 1 RGB, 2 has alpha, 4 all pixels are grey, 8 alpha is 255 everywhere
    varint x 2  width - 1 and height - 1, 7 bits per byte, lowest first
    ...         the coded pixels, without channels that the flags imply
    4 bytes     CRC-32 of the decoded planes, big-endian
"""

from __future__ import annotations

import zlib
from array import array
from functools import lru_cache
from itertools import chain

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
MAX_NEW = 0.5          # nor if more of the pixels differ from all their neighbours
MAX_SAMPLES = 3_000_000  # try photo.py on at most so many, about three minutes
MAX_WORK = 2_000_000   # yes/no questions; this many take about two minutes, also to decode
MAX_KNOWN = 20_000     # surroundings remembered, to limit memory
RGB, ALPHA, GREY, OPAQUE = 1, 2, 4, 8
GRAPHICS, PHOTO = 0, 1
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
        if not -738 <= e1 <= 738:  # otherwise every change rounds to 0, as |v| <= LIMIT
            w1[:] = [w + ((v * e1 + 16777216) >> 25) for w, v in zip(w1, x)]
        if not -738 <= e2 <= 738:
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


class TooLong(Exception):
    pass


def write_mixed(image: JxlImage, below: float = float("inf"), method: int = GRAPHICS) -> bytes | None:
    """The file for ``image``, coded as graphics or as a photo, or None if it would not be shorter than ``below`` bytes."""
    if not can_mix(image):
        raise ValueError("context mixing needs 8-bit grey or RGB, optionally with alpha, up to 2**24 pixels")
    flags, planes = _simplify(image)
    head = MIXED_SIGNATURE + bytes([method << 4 | flags]) + _varint(image.width - 1) + _varint(image.height - 1)
    try:
        if method == PHOTO:
            from .photo import encode_planes  # needs numpy
            body = encode_planes(planes, below - len(head) - 4)
        else:
            body = encode_colors(_pack(planes), image.width, image.height, len(planes), below - len(head) - 4)
    except TooLong:
        return None
    data = head + body + _checksum(image.planes)
    return data if len(data) < below else None


def read_mixed(data: bytes) -> JxlImage:
    """Decode a file from :func:`write_mixed`."""
    if len(data) < 10 or data[:2] != MIXED_SIGNATURE:
        raise JxlError("truncated .mahi file")
    flags = data[2]
    method = flags >> 4
    if method not in (GRAPHICS, PHOTO):
        raise JxlError("this .mahi file needs a newer version of mahi")
    w, pos = _read_varint(data, 3)
    h, pos = _read_varint(data, pos)
    w, h = w + 1, h + 1
    if w * h > MAX_PIXELS or flags & GREY and not flags & RGB or flags & OPAQUE and not flags & ALPHA:
        raise JxlError("invalid .mahi header")
    colored = 3 if flags & RGB and not flags & GREY else 1
    stored = colored + (flags & (ALPHA | OPAQUE) == ALPHA)
    if method == PHOTO:
        from .photo import decode_planes
        planes = decode_planes(data[pos:-4], w, h, stored)
    else:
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


def few_colors(image: JxlImage) -> bool:
    """Is this more like a graphic than like a photo?"""
    colors = set(zip(*(chain.from_iterable(p) for p in image.planes)))
    return len(colors) <= max(MAX_COLORS * image.width * image.height, 256)


def worth_as_photo(image: JxlImage) -> bool:
    return can_mix(image) and image.width * image.height * len(_simplify(image)[1]) <= MAX_SAMPLES


def worth_mixing(image: JxlImage) -> bool:
    """A quick guess whether context mixing may win in reasonable time."""
    if not can_mix(image) or image.width * image.height > MAX_WORK or not few_colors(image):
        return False
    _, planes = _simplify(image)
    w, colors = image.width, _pack(planes)
    new = sum(v != left and v != up and v != before and v != after for v, left, up, before, after in zip(
        colors[w:], colors[w - 1:], colors, [None] + colors, colors[1:]))
    if new > MAX_NEW * len(colors) and len(colors) > 10_000:  # small images take no time
        return False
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

    Gives up with TooLong once the result has ``below`` bytes.
    """
    coder = _Coder(w * h, None)
    coder.below = below
    _run(coder, colors, w, h, channels)
    coder.out.append((coder.lo >> 24) + 1)  # one byte is enough to end inside the interval
    return bytes(coder.out)


def decode_colors(data: bytes, w: int, h: int, channels: int) -> list[int]:
    colors = [0] * (w * h)
    coder = _Coder(w * h, data)
    _run(coder, colors, w, h, channels)
    if coder.pos != len(data) + 3:
        raise JxlError("damaged .mahi file: it has extra bytes")
    return colors


class _Surroundings:
    """What the coder derives from the pixels around one position.

    Graphics repeat the same surroundings over and over, so these are kept.
    """

    __slots__ = ("near", "mid", "slots", "edges", "same", "fixed", "questions")

    def __init__(self, near, right2, left2, row, above):
        """``near``: the 12 nearest pixels. ``right2`` and ``left2``: two rows up and two to
        the side. ``row``: 4 to 11 to the left. ``above``: 3 to 6 right and left, one row up."""
        mix = _mix
        W, N, NW, NE, WW, NN = near[:6]
        key = 1
        for v in near[:6]:
            key = mix(key, v)
        mid = key
        for v in near[6:]:
            key = mix(key, v)
        big = huge = mix(mix(key, right2), left2)
        for v in row:
            huge = mix(huge, v)
        for v in above:
            huge = mix(huge, v)
        same = 1
        for i in range(1, 10):
            same = same * 11 + near.index(near[i])
        self.near, self.mid, self.same = near, mid, same
        self.slots = [mix(k, m) >> (64 - MATCH_BITS) for m, k in enumerate((mid, big, huge))]
        self.edges = (W == N) | (N == NW) << 1 | (N == NE) << 2 | (W == WW) << 3
        self.fixed = [
            mix(100, 0), mix(101, W), mix(102, N), mix(mix(103, W), N), mix(mix(mix(104, W), N), NW),
            mix(mix(mix(mix(105, W), N), NW), NE), mix(106, mid), mix(107, big), mix(108, huge), mix(109, same),
            mix(mix(110, N), NE), mix(mix(mix(111, W), WW), N), mix(mix(mix(112, N), NN), W)]
        self.questions = {}

    def ask(self, state):
        """The yes/no questions for this pixel: (colour, contexts, both weight sets) each.

        ``state``: the three repeat predictions, how long each has held, recent results.
        """
        mix = _mix
        r0, r1, r2, run0, run1, run2, recent = state
        repeat, run = state[:3], state[3:6]
        best = 2 if run2 else 1 if run1 else 0
        W, N, NW, NE, WW, NN = self.near[:6]
        likely = [repeat[best]] if run[best] >= 5 else []
        candidates = []
        for c in likely + [W, N, r1, r0, NE, NW, WW, NN]:
            if c >= 0 and c not in candidates:
                candidates.append(c)
                if len(candidates) == MAX_CANDIDATES:
                    break
        contexts = self.fixed + [
            mix(mix(113, r1 & M64), run1), mix(mix(114, r0 & M64), run0), mix(mix(115, r2 & M64), run2),
            mix(mix(mix(116, repeat[best] & M64), W), N), 0,  # 0: the column, filled in later
            mix(mix(118, self.same), run1 * 16 + run0), mix(mix(119, run2 * 16 + run1), recent)]
        out = []
        for j, c in enumerate(candidates):
            agree = (c == r0) | (c == r1) << 1 | (c == r2) << 2
            which = j * 8 + agree
            out.append((c, [mix(k, 1000003 + which) for k in contexts], which,
                        j * 160 + self.edges * 10 + run[best]))
        return out


def _look(im, x: int, y: int, w: int) -> _Surroundings:
    """The surroundings of any pixel; places outside the image repeat a neighbour."""
    at = y * w + x
    fallback = im[at - w] if y else im[at - 1] if x else 0

    def g(dx, dy):
        if y + dy >= 0 and 0 <= x + dx < w:
            return im[at + dy * w + dx]
        return fallback if dy or not x else im[at - 1]

    near = (g(-1, 0), g(0, -1), g(-1, -1), g(1, -1), g(-2, 0), g(0, -2), g(2, -1), g(-2, -1), g(1, -2),
            g(-1, -2), g(-3, 0), g(0, -3))
    return _Surroundings(near, g(2, -2), g(-2, -2), [g(-i, 0) for i in range(4, 12)],
                         [g(i, -1) for k in range(3, 7) for i in (k, -k)])


def _run(coder: _Coder, colors: list[int], w: int, h: int, channels: int) -> None:
    """Encode ``colors``, or fill them in when ``coder`` decodes."""
    decoding = coder.data is not None
    code, mix = coder.code, _mix
    im = array("I", colors)
    tables = [array("i", [-1]) * (1 << MATCH_BITS) for _ in range(3)]
    t0, t1, t2 = tables
    p0 = p1 = p2 = -1   # where each repeat predictor reads
    n0 = n1 = n2 = 0    # for how many pixels it has been right
    bucket = [_bucket(n) for n in range(257)]
    columns = {}        # per question: the contexts for each column
    known = {}
    recent = 0
    for y in range(h):
        if not decoding and len(coder.out) >= coder.below:
            raise TooLong
        for x in range(w):
            at = y * w + x
            if y > 2 and 11 <= x < w - 6:
                up = at - w
                place = (im[at - 11:at].tobytes(), im[up - 6:up + 7].tobytes(),
                         im[up - w - 2:up - w + 3].tobytes(), im[up - w - w])
                around = known.get(place)
                if around is None:
                    if len(known) > MAX_KNOWN:
                        known.clear()
                    around = known[place] = _look(im, x, y, w)
            else:
                around = _look(im, x, y, w)

            s0, s1, s2 = around.slots
            if n0 and p0 >= 0:
                p0 += 1
            else:
                p0 = t0[s0]
                n0 = 1 if p0 >= 0 else 0
            t0[s0] = at
            if n1 and p1 >= 0:
                p1 += 1
            else:
                p1 = t1[s1]
                n1 = 1 if p1 >= 0 else 0
            t1[s1] = at
            if n2 and p2 >= 0:
                p2 += 1
            else:
                p2 = t2[s2]
                n2 = 1 if p2 >= 0 else 0
            t2[s2] = at
            r0 = im[p0] if p0 >= 0 else -1
            r1 = im[p1] if p1 >= 0 else -1
            r2 = im[p2] if p2 >= 0 else -1
            state = (r0, r1, r2, bucket[n0 if n0 < 256 else 256], bucket[n1 if n1 < 256 else 256],
                     bucket[n2 if n2 < 256 else 256], recent)
            questions = around.questions.get(state)
            if questions is None:
                questions = around.questions[state] = around.ask(state)

            v = im[at]
            first = True
            for c, contexts, set1, set2 in questions:
                column = columns.get(set1)
                if column is None:
                    column = columns[set1] = [mix(mix(117, i), 1000003 + set1) for i in range(w)]
                contexts[17] = column[x]
                if code(c == v, contexts, set1, set2):
                    v = c
                    recent = (recent << 2 | (not first)) & 255
                    break
                first = False
            else:
                v = _new_color(code, None if decoding else v, channels, around.near, around.mid, r0 & M64, r1 & M64)
                recent = (recent << 2 | 2) & 255
            im[at] = v
            n0 = n0 + 1 if r0 == v else 0
            n1 = n1 + 1 if r1 == v else 0
            n2 = n2 + 1 if r2 == v else 0
    if decoding:
        colors[:] = im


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
