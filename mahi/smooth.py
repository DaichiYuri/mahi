"""The smooth layer: antialiased shapes in true colour, painted under the pixels.

:mod:`mahi.shapes` works on palette indices and draws hard edges. Most logos and
interfaces have soft ones, where every edge pixel is a blend of two colours. This
layer predicts those blends. It is subtracted from the colour channels before any
other transform, so a palette, stamps and hard shapes can still follow.

Geometry is in 1/16 pixel. Each pixel row is cut into 16 lines, and each line adds
the exact horizontal overlap of the shape with every pixel, so coverage runs from
0 to 256. All of it is integer arithmetic, so encoder and decoder agree exactly.
"""

from __future__ import annotations

from itertools import accumulate
from math import isqrt

from .bitstream import BitReader, BitWriter, JxlError
from .entropy import SymbolReader, decode_histograms
from .fields import Bits, BitsOffset, pack_signed, read_u32, unpack_signed, write_u32

UNIT = 16
ROUNDED, OVAL, OUTLINE = range(3)
NAMES = ("rounded rectangle", "oval", "outline")
MAX_POINTS = 4096
_COUNT_DIST = (Bits(4), BitsOffset(6, 16), BitsOffset(12, 80), BitsOffset(16, 4176))
MAX_LINES = 1 << 24                  # total height of all outlines' edges: bounds decoding time
_LIMIT = 1 << 20                     # coordinates stay far inside this


class SmoothShape:
    """``color`` has one value per channel; ``params`` by kind, in 1/16 pixel:

    * ROUNDED: x0, y0, x1, y1, corner radius
    * OVAL: cx, cy, half width at the centre line, half height, slant (1/64).
      Horizontal cuts of any ellipse shrink towards the ends and shift linearly,
      so the slant replaces an angle.
    * OUTLINE: x0, y0, x1, y1, ... of a polygon
    """

    __slots__ = ("kind", "color", "params")

    def __init__(self, kind: int, color, params):
        self.kind, self.color, self.params = kind, tuple(color), tuple(params)

    def __eq__(self, o):
        return (self.kind, self.color, self.params) == (o.kind, o.color, o.params)

    def __repr__(self) -> str:
        what = f"{len(self.params) // 2} points" if self.kind == OUTLINE else \
            ", ".join(f"{p / (UNIT if i < 4 or self.kind == ROUNDED else 64):g}" for i, p in enumerate(self.params))
        return f"{NAMES[self.kind]}(color={self.color}, {what})"

    def y_range(self) -> tuple[int, int]:
        """First and last line (1/16 pixel) that may be covered, end exclusive."""
        p = self.params
        if self.kind == ROUNDED:
            return p[1], p[3]
        if self.kind == OVAL:
            return p[1] - p[3], p[1] + p[3]
        return min(p[1::2]), max(p[1::2])

    def cuts(self, first: int, last: int):
        """(line, x_start, x_end) runs for lines in [first, last)."""
        lo, hi = self.y_range()
        first, last = max(first, lo), min(last, hi)
        p = self.params
        if self.kind == ROUNDED:
            x0, y0, x1, y1, r = p
            for y in range(first, last):
                d = min(y - y0, y1 - 1 - y)      # whole lines from the nearer edge
                inset = 0
                if d < r:
                    v = 2 * (r - d) - 1          # in half units, at the line's middle
                    inset = r - ((isqrt((4 * r * r - v * v) << 8) + 16) >> 5)
                yield y, x0 + inset, x1 - inset
        elif self.kind == OVAL:
            cx, cy, hw, hh, slant = p
            for y in range(first, last):
                v = 2 * (y - cy) + 1
                half = (hw * isqrt((4 * hh * hh - v * v) << 8) + 16 * hh) // (32 * hh)
                mid = cx + ((slant * v + 64) >> 7)
                yield y, mid - half, mid + half
        else:
            pts = list(zip(p[::2], p[1::2]))
            starts: dict[int, list] = {}
            for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                if ay > by:
                    ax, ay, bx, by = bx, by, ax, ay
                if ay < by and by > first:
                    starts.setdefault(max(ay, first), []).append((ax, ay, bx - ax, by - ay, by))
            active: list = []
            for y in range(first, last):
                active = [e for e in active if e[4] > y] + starts.get(y, [])
                xs = sorted(ax + ((2 * y + 1 - 2 * ay) * dx + dy) // (2 * dy) for ax, ay, dx, dy, _ in active)
                for a, b in zip(xs[::2], xs[1::2]):
                    yield y, a, b


def _coverage_rows(shape: SmoothShape, width: int, height: int):
    """(row, first pixel, coverage list) for every pixel row the shape touches."""
    lo, hi = shape.y_range()
    row, runs = None, []
    limit = width * UNIT

    def finish():
        a, b = min(r[0] for r in runs) >> 4, min(width, (max(r[1] for r in runs) >> 4) + 1)
        steps = [0] * (b - a + 2)
        for s, e in runs:
            i, f = (s >> 4) - a, s & 15
            steps[i] += 16 - f
            steps[i + 1] += f
            i, f = (e >> 4) - a, e & 15
            steps[i] -= 16 - f
            steps[i + 1] -= f
        return row, a, list(accumulate(steps[:b - a]))

    for y, s, e in shape.cuts(max(lo, 0), min(hi, height * UNIT)):
        s, e = max(s, 0), min(e, limit)
        if s >= e:
            continue
        if y >> 4 != row:
            if runs:
                yield finish()
            row, runs = y >> 4, []
        runs.append((s, e))
    if runs:
        yield finish()


class SmoothLayer:
    """Background colour and shapes from bottom to top.

    Colours are premultiplied by alpha while painting (alpha, if any, is the last
    channel), which is how renderers blend.
    """

    KIND, NEW_COLOR, COLOR, POS, SIZE, RADIUS, SLANT, POINTS, STEP_X, STEP_Y = range(10)

    def __init__(self, background, shapes, bits: int, has_alpha: bool):
        self.background = tuple(background)
        self.shapes = shapes
        self.bits = bits
        self.has_alpha = has_alpha

    @property
    def num_channels(self) -> int:
        return len(self.background)

    def premultiplied(self, color) -> list[int]:
        """Channel values times 256, colours scaled by alpha."""
        if not self.has_alpha:
            return [c << 8 for c in color]
        top = (1 << self.bits) - 1
        return [((c * color[-1] << 8) + top // 2) // top for c in color[:-1]] + [color[-1] << 8]

    # -------------------------------------------------------------- painting
    def paint(self, width: int, height: int) -> list[list[list[int]]]:
        planes = [[[v] * width for _ in range(height)] for v in self.premultiplied(self.background)]
        for s in self.shapes:
            fill = self.premultiplied(s.color)
            for y, x, cover in _coverage_rows(s, width, height):
                for plane, f in zip(planes, fill):
                    row = plane[y]
                    row[x:x + len(cover)] = [f if c == 256 else v + ((f - v) * c >> 8)
                                             for v, c in zip(row[x:x + len(cover)], cover)]
        return self._finish(planes)

    def _finish(self, planes):
        if not self.has_alpha:
            return [[[(v + 128) >> 8 for v in r] for r in p] for p in planes]
        top = (1 << self.bits) - 1
        alpha = [[(v + 128) >> 8 for v in r] for r in planes[-1]]
        out = []
        for p, bg in zip(planes[:-1], self.background):
            out.append([[bg if a == 0 else min(top, (v * top + (q >> 1)) // q)
                         for v, q, a in zip(r, qr, ar)]
                        for r, qr, ar in zip(p, planes[-1], alpha)])
        return out + [alpha]

    def add_to(self, planes: list[list[list[int]]]) -> None:
        """planes += canvas, in place."""
        height, width = len(planes[0]), len(planes[0][0])
        for rows, canvas in zip(planes, self.paint(width, height)):
            for row, c in zip(rows, canvas):
                row[:] = [a + b for a, b in zip(row, c)]

    # -------------------------------------------------------------- bitstream
    def _symbols(self):
        known: list[tuple] = []
        at = (0, 0)
        for s in self.shapes:
            yield self.KIND, s.kind
            if s.color in known:
                yield self.NEW_COLOR, known.index(s.color) + 1
            else:
                yield self.NEW_COLOR, 0
                for c in s.color:
                    yield self.COLOR, c
                known.append(s.color)
            p = s.params
            for i in range(2):
                yield self.POS, pack_signed(p[i] - at[i])
            at = p[:2]
            if s.kind == ROUNDED:
                yield self.SIZE, p[2] - p[0] - 1
                yield self.SIZE, p[3] - p[1] - 1
                yield self.RADIUS, p[4]
            elif s.kind == OVAL:
                yield self.SIZE, p[2] - 1
                yield self.SIZE, pack_signed(p[3] - p[2])
                yield self.SLANT, pack_signed(p[4])
            else:
                yield self.POINTS, len(p) // 2 - 3
                for i in range(2, len(p)):
                    yield (self.STEP_Y if i & 1 else self.STEP_X), pack_signed(p[i] - p[i - 2])

    def write(self, bw: BitWriter) -> None:
        import numpy as np
        from .entropy_encode import EntropyEncoder
        bw.write(5, self.bits)
        bw.write(2, self.num_channels - 1)
        bw.write_bool(self.has_alpha)
        for c in self.background:
            bw.write(self.bits, c)
        write_u32(bw, len(self.shapes), *_COUNT_DIST)
        if self.shapes:
            ctx, val = (np.array(c, dtype=np.int64) for c in zip(*self._symbols()))
            enc = EntropyEncoder(10, [(ctx, val)])
            enc.write_header(bw)
            enc.write_symbols(bw, ctx, val)

    @staticmethod
    def read(br: BitReader) -> "SmoothLayer":
        bits, n = br.read(5), br.read(2) + 1
        has_alpha = br.read_bool()
        if not 1 <= bits <= 16:
            raise JxlError("invalid smooth layer")
        layer = SmoothLayer([br.read(bits) for _ in range(n)], [], bits, has_alpha)
        count = read_u32(br, *_COUNT_DIST)
        if not count:
            return layer
        S = SmoothLayer
        reader = SymbolReader(decode_histograms(br, 10), br)
        known: list[tuple] = []
        at = (0, 0)
        edge_lines = 0

        def signed(ctx):
            return unpack_signed(reader.read(ctx))

        for _ in range(count):
            kind, ref = reader.read(S.KIND), reader.read(S.NEW_COLOR)
            if kind > OUTLINE or ref > len(known):
                raise JxlError("invalid smooth shape")
            if ref == 0:
                known.append(tuple(reader.read(S.COLOR) for _ in range(n)))
                if max(known[-1]) >> bits:
                    raise JxlError("invalid smooth shape colour")
            color = known[ref - 1]
            at = tuple(at[i] + signed(S.POS) for i in range(2))
            if kind == ROUNDED:
                w, h = reader.read(S.SIZE) + 1, reader.read(S.SIZE) + 1
                p = [*at, at[0] + w, at[1] + h, reader.read(S.RADIUS)]
                if 2 * p[4] > min(w, h):
                    raise JxlError("invalid corner radius")
            elif kind == OVAL:
                hw = reader.read(S.SIZE) + 1
                p = [*at, hw, hw + signed(S.SIZE), signed(S.SLANT)]
                if p[3] < 1:
                    raise JxlError("invalid oval")
            else:
                points = reader.read(S.POINTS) + 3
                if points > MAX_POINTS:
                    raise JxlError("outline too long")
                p = list(at)
                for i in range(2, 2 * points):
                    p.append(p[i - 2] + signed(S.STEP_Y if i & 1 else S.STEP_X))
            if max(map(abs, p)) >= _LIMIT:
                raise JxlError("smooth shape out of range")
            layer.shapes.append(SmoothShape(kind, color, p))
            if kind == OUTLINE:
                edge_lines += sum(abs(b - a) for a, b in zip(p[1::2], p[3::2]))
                if edge_lines > MAX_LINES:
                    raise JxlError("smooth layer too complex")
            br.check_bounds("smooth layer")
        if not reader.check_final_state():
            raise JxlError("ANS final state mismatch in smooth layer")
        return layer
