"""The shape layer: filled shapes and stamps painted under the residual channel.

This is what .mahi adds to JPEG XL. A shape layer is a background value plus a
list of shapes, painted in order (later shapes cover earlier ones). The
encoder subtracts the painted canvas from the index channel, and the decoder
adds it back, so whatever the shapes get wrong stays in the ordinary modular
stream and the result is always lossless.

Encoder and decoder must paint exactly the same pixels, so everything here is
integer arithmetic. Circles and ellipses are in quarter pixels, polygon
vertices are pixel centres and their outline belongs to the shape.
"""

from __future__ import annotations

from math import isqrt

from .bitstream import BitReader, BitWriter, JxlError
from .entropy import SymbolReader, decode_histograms
from .fields import Bits, BitsOffset, pack_signed, read_u32, unpack_signed, write_u32

RECT, CIRCLE, ELLIPSE, POLYGON = range(4)
NAMES = ("rectangle", "circle", "ellipse", "polygon")
SUB = 4               # circle and ellipse units per pixel
ANGLE_BITS = 6        # ellipse angle in steps of 180/64 degrees
MAX_VERTICES = 34     # 3 + a 5-bit count
MAX_STAMP = 64        # largest stamp width and height
HAS_STAMPS = 16       # flag in the coord_bits field, whose value stays below 16
_COUNT_DIST = (Bits(4), BitsOffset(6, 16), BitsOffset(12, 80), BitsOffset(16, 4176))

# round(4096 * cos(pi * k / 64)) for k = 0..32; the rest follows by symmetry.
_COS = (4096, 4091, 4076, 4052, 4017, 3973, 3920, 3857, 3784, 3703, 3612, 3513, 3406, 3290, 3166,
        3035, 2896, 2751, 2598, 2440, 2276, 2106, 1931, 1751, 1567, 1380, 1189, 995, 799, 601, 401,
        201, 0)


def _cos_sin(k: int) -> tuple[int, int]:
    if k <= 32:
        return _COS[k], _COS[32 - k]
    return -_COS[64 - k], _COS[k - 32]


class Shape:
    """One filled shape. ``params`` by kind:

    * RECT: x, y, w, h
    * CIRCLE: cx, cy, r (quarter pixels)
    * ELLIPSE: cx, cy, a, b (quarter pixels), angle step
    * POLYGON: x0, y0, x1, y1, ... (pixels)
    """

    __slots__ = ("kind", "value", "params")

    def __init__(self, kind: int, value: int, params):
        self.kind = kind
        self.value = value
        self.params = tuple(params)

    def __eq__(self, other):
        return (self.kind, self.value, self.params) == (other.kind, other.value, other.params)

    def __repr__(self) -> str:
        return f"{NAMES[self.kind]}(value={self.value}, params={self.params})"

    def spans(self, width: int, height: int):
        """Covered pixels as (y, x_start, x_end) runs, clipped to the canvas."""
        for y, a, b in _SPANS[self.kind](self.params, height):
            a, b = max(a, 0), min(b + 1, width)
            if a < b and 0 <= y < height:
                yield y, a, b


# ------------------------------------------------------------------ rasterising
# Each generator yields (y, first_x, last_x), possibly outside the canvas in x.
def _rect_spans(p, height):
    x, y, w, h = p
    for yy in range(y, min(y + h, height)):
        yield yy, x, x + w - 1


def _circle_spans(p, height):
    cx, cy, r = p
    for y in range(max(0, -((r - cy) // SUB)), min(height, (cy + r) // SUB + 1)):
        s = isqrt(r * r - (SUB * y - cy) ** 2)
        yield y, -((s - cx) // SUB), (cx + s) // SUB


def _ellipse_spans(p, height):
    cx, cy, a, b, k = p
    c, s = _cos_sin(k)
    a2, b2 = a * a, b * b
    # (dx c + dy s)^2 b^2 + (dy c - dx s)^2 a^2 <= a^2 b^2 4096^2, solved for dx.
    A = c * c * b2 + s * s * a2
    B1 = c * s * (b2 - a2)
    C2 = s * s * b2 + c * c * a2
    lim = a2 * b2 << 24
    r = max(a, b)
    for y in range(max(0, -((r - cy) // SUB)), min(height, (cy + r) // SUB + 1)):
        dy = SUB * y - cy
        B = dy * B1
        disc = B * B - A * (dy * dy * C2 - lim)
        if disc < 0:
            continue
        q = isqrt(disc)
        lo, hi = -((B + q) // A), (q - B) // A
        yield y, -((-cx - lo) // SUB), (cx + hi) // SUB


def _polygon_spans(p, height):
    pts = list(zip(p[::2], p[1::2]))
    edges = list(zip(pts, pts[1:] + pts[:1]))
    for y in range(max(0, min(p[1::2])), min(height, max(p[1::2]) + 1)):
        cross = []
        for (x0, y0), (x1, y1) in edges:
            if y0 == y1:
                if y == y0:
                    yield y, min(x0, x1), max(x0, x1)
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            if y0 <= y <= y1:
                num, den = x0 * (y1 - y0) + (y - y0) * (x1 - x0), y1 - y0
                lo, hi = num // den, -(-num // den)
                if lo == hi:
                    yield y, lo, lo        # the outline is part of the shape
                if y < y1:                 # half-open, so vertices count once
                    cross.append((lo, hi))
        cross.sort()
        for (_, left), (right, _) in zip(cross[::2], cross[1::2]):
            yield y, left, right


_SPANS = (_rect_spans, _circle_spans, _ellipse_spans, _polygon_spans)


# ------------------------------------------------------------------ stamps
class Stamps:
    """Small pictures that occur several times: letters, icons, tiles.

    ``sizes`` lists each stamp's (w, h), ``places`` its uses as (stamp, x, y).
    The pictures are stacked in one ``sheet``, coded as a meta channel ahead of
    the palette. Sheet values are pixel value + 1, and 0 is transparent.
    """

    # Entropy contexts. Position is relative to the previous stamp: the bottom
    # edges line up in a row of text, and x continues after the previous stamp.
    WIDTH, HEIGHT, STAMP, DY, DX_SAME_ROW, DX_NEW_ROW = range(6)

    def __init__(self, sizes, places, sheet=None):
        self.sizes = sizes
        self.places = places
        self.sheet = sheet

    @property
    def sheet_size(self) -> tuple[int, int]:
        return max(w for w, _ in self.sizes), sum(h for _, h in self.sizes)

    def _runs(self):
        """Per stamp, its opaque pixels as (dy, x_start, values)."""
        out, top = [], 0
        for w, h in self.sizes:
            runs = []
            for y in range(h):
                row, x = self.sheet[top + y], 0
                while x < w:
                    if row[x] <= 0:
                        x += 1
                        continue
                    a = x
                    while x < w and row[x] > 0:
                        x += 1
                    runs.append((y, a, [v - 1 for v in row[a:x]]))
            out.append(runs)
            top += h
        return out

    def paint(self, rows: list[list[int]]) -> None:
        height, width = len(rows), len(rows[0])
        runs = self._runs()
        for g, x, y in self.places:
            w, h = self.sizes[g]
            if x < 0 or y < 0 or x + w > width or y + h > height:
                raise JxlError("stamp outside the image")
            for dy, a, values in runs[g]:
                rows[y + dy][x + a:x + a + len(values)] = values

    def _symbols(self):
        for w, h in self.sizes:
            yield self.WIDTH, w - 1
            yield self.HEIGHT, h - 1
        end = bottom = 0
        for g, x, y in self.places:
            w, h = self.sizes[g]
            dy = y + h - bottom
            yield self.STAMP, g
            yield self.DY, pack_signed(dy)
            yield (self.DX_NEW_ROW if dy > 8 else self.DX_SAME_ROW), pack_signed(x - end)
            end, bottom = x + w, y + h

    def write(self, bw: BitWriter) -> None:
        import numpy as np
        from .entropy_encode import EntropyEncoder
        write_u32(bw, len(self.sizes), *_COUNT_DIST)
        write_u32(bw, len(self.places), *_COUNT_DIST)
        ctx, val = (np.array(c, dtype=np.int64) for c in zip(*self._symbols()))
        enc = EntropyEncoder(6, [(ctx, val)])
        enc.write_header(bw)
        enc.write_symbols(bw, ctx, val)

    @staticmethod
    def read(br: BitReader) -> "Stamps":
        num_stamps, num_places = read_u32(br, *_COUNT_DIST), read_u32(br, *_COUNT_DIST)
        if not num_stamps:
            raise JxlError("empty stamp sheet")
        reader = SymbolReader(decode_histograms(br, 6), br)
        sizes, places = [], []
        S = Stamps
        for _ in range(num_stamps):
            w, h = reader.read(S.WIDTH) + 1, reader.read(S.HEIGHT) + 1
            if max(w, h) > MAX_STAMP:
                raise JxlError("stamp too large")
            sizes.append((w, h))
        end = bottom = 0
        for i in range(num_places):
            g = reader.read(S.STAMP)
            if g >= num_stamps:
                raise JxlError("invalid stamp index")
            dy = unpack_signed(reader.read(S.DY))
            end += unpack_signed(reader.read(S.DX_NEW_ROW if dy > 8 else S.DX_SAME_ROW))
            bottom += dy
            places.append((g, end, bottom - sizes[g][1]))
            end += sizes[g][0]
            if not i & 255:
                br.check_bounds("stamps")
        br.check_bounds("stamps")
        if not reader.check_final_state():
            raise JxlError("ANS final state mismatch in stamps")
        return Stamps(sizes, places)


# ------------------------------------------------------------------ the layer
class ShapeLayer:
    """Background value plus shapes, and how they are stored.

    Bit layout (after the transform id):

        value_bits:5  coord_bits:4  has_stamps:1  background:value_bits  count:U32
        per shape: kind:2  value:value_bits  geometry
        then the stamps, which are painted on top of all shapes

    Geometry is raw fixed-width fields. Positions in an image are close to
    uniformly distributed, so entropy coding them would gain less than its
    histograms cost. What does repeat is size (rows of dots, buttons, bars),
    so a shape may reuse the size of the previous shape of its kind for 1 bit.
    """

    def __init__(self, background: int, shapes: list[Shape], value_bits: int, coord_bits: int,
                 stamps: Stamps | None = None):
        self.stamps = stamps
        self.background = background
        self.shapes = shapes
        self.value_bits = value_bits
        self.coord_bits = coord_bits

    def renumbered(self, rank: list[int]) -> "ShapeLayer":
        """The same layer after pixel value v became ``rank[v]``."""
        stamps = self.stamps and Stamps(self.stamps.sizes, self.stamps.places,
                                        [[v and rank[v - 1] + 1 for v in row] for row in self.stamps.sheet])
        background = rank[self.background]
        shapes = [Shape(s.kind, rank[s.value], s.params) for s in self.shapes]
        bits = max([1, background.bit_length()] + [s.value.bit_length() for s in shapes])
        return ShapeLayer(background, shapes, bits, self.coord_bits, stamps)

    # -------------------------------------------------------------- painting
    def paint(self, width: int, height: int) -> list[list[int]]:
        rows = [[self.background] * width for _ in range(height)]
        for s in self.shapes:
            v = s.value
            for y, a, b in s.spans(width, height):
                rows[y][a:b] = [v] * (b - a)
        if self.stamps:
            self.stamps.paint(rows)
        return rows

    def add_to(self, rows: list[list[int]], sign: int = 1) -> None:
        """rows += sign * canvas, in place."""
        height, width = len(rows), len(rows[0]) if rows else 0
        for row, canvas in zip(rows, self.paint(width, height)):
            row[:] = [r + sign * c for r, c in zip(row, canvas)]

    # -------------------------------------------------------------- bitstream
    def write(self, bw: BitWriter) -> None:
        bw.write(5, self.value_bits)
        bw.write(5, self.coord_bits | (HAS_STAMPS if self.stamps else 0))
        bw.write(self.value_bits, self.background)
        write_u32(bw, len(self.shapes), *_COUNT_DIST)
        last_size: dict[int, tuple] = {}
        for s in self.shapes:
            write_shape(bw, s, self.value_bits, self.coord_bits, last_size)
        if self.stamps:
            self.stamps.write(bw)

    @staticmethod
    def read(br: BitReader) -> "ShapeLayer":
        vb, cb = br.read(5), br.read(5)
        has_stamps, cb = cb & HAS_STAMPS, cb & (HAS_STAMPS - 1)
        layer = ShapeLayer(br.read(vb), [], vb, cb)
        last_size: dict[int, tuple] = {}
        for _ in range(read_u32(br, *_COUNT_DIST)):
            layer.shapes.append(_read_shape(br, vb, cb, last_size))
            br.check_bounds("shape list")
        if has_stamps:
            layer.stamps = Stamps.read(br)
        return layer


def _size_fields(kind: int, cb: int) -> tuple[int, ...]:
    r = cb + 2  # quarter pixels
    return {RECT: (cb, cb), CIRCLE: (r,), ELLIPSE: (r, r, ANGLE_BITS)}[kind]


def _split(s: Shape):
    """(position, size) as the raw non-negative fields that are stored."""
    if s.kind == RECT:
        x, y, w, h = s.params
        return (x, y), (w - 1, h - 1)
    if s.kind == CIRCLE:
        return s.params[:2], (s.params[2] - 1,)
    cx, cy, a, b, k = s.params
    return (cx, cy), (a - 1, b - 1, k)


def write_shape(bw: BitWriter, s: Shape, vb: int, cb: int, last_size: dict) -> None:
    bw.write(2, s.kind)
    bw.write(vb, s.value)
    if s.kind == POLYGON:
        xs, ys = s.params[::2], s.params[1::2]
        x0, y0 = min(xs), min(ys)
        # Bounding box corner, then vertices with just enough bits to span it.
        xb, yb = (max(xs) - x0).bit_length(), (max(ys) - y0).bit_length()
        bw.write(5, len(xs) - 3)
        for v, n in ((x0, cb), (y0, cb), (xb, 5), (yb, 5)):
            bw.write(n, v)
        for x, y in zip(xs, ys):
            bw.write(xb, x - x0)
            bw.write(yb, y - y0)
        return
    pos, size = _split(s)
    prev = last_size.get(s.kind)
    if prev is not None:
        bw.write_bool(size == prev)
    pos_bits = cb if s.kind == RECT else cb + 2
    for v in pos:
        bw.write(pos_bits, v)
    if size != prev:
        for v, n in zip(size, _size_fields(s.kind, cb)):
            bw.write(n, v)
    last_size[s.kind] = size


def _read_shape(br: BitReader, vb: int, cb: int, last_size: dict) -> Shape:
    kind, value = br.read(2), br.read(vb)
    if kind == POLYGON:
        n = br.read(5) + 3
        x0, y0, xb, yb = br.read(cb), br.read(cb), br.read(5), br.read(5)
        params = []
        for _ in range(n):
            params += [x0 + br.read(xb), y0 + br.read(yb)]
        return Shape(kind, value, params)
    prev = last_size.get(kind)
    same = prev is not None and br.read_bool()
    pos_bits = cb if kind == RECT else cb + 2
    x, y = br.read(pos_bits), br.read(pos_bits)
    size = prev if same else tuple(br.read(n) for n in _size_fields(kind, cb))
    last_size[kind] = size
    if kind == ELLIPSE:
        return Shape(kind, value, (x, y, size[0] + 1, size[1] + 1, size[2]))
    return Shape(kind, value, (x, y) + tuple(v + 1 for v in size))


def shape_bits(s: Shape, vb: int, cb: int, last_size: dict) -> int:
    """Exact stored size of ``s``; ``last_size`` is not modified."""
    bw = BitWriter()
    write_shape(bw, s, vb, cb, dict(last_size))
    return bw.bits_written
