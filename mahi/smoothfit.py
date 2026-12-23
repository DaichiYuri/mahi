"""Finding a smooth layer (encoder only). See :mod:`mahi.smooth`.

1. Flat areas of one colour are the insides of shapes. The pixels between them
   are edges, blends of the two colours next to them.
2. Going from large areas to small, each area's coverage of every edge pixel is
   read off its blend. The half-coverage line is the outline, to a fraction of a
   pixel.
3. A rounded rectangle, an oval and polygons of several accuracies are fitted to
   the outline and scored by the size of the error they leave plus their own size.
   Pixels of areas still to be painted do not count, so a shape may run on under
   what covers it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours, label

from .smooth import MAX_POINTS, OUTLINE, OVAL, ROUNDED, UNIT, SmoothLayer, SmoothShape

MIN_AREA = 12            # smallest flat area that is taken for a shape
MAX_AREAS = 400
MAX_WORK = 60_000_000    # pixels compared in one image; areas after that are left out
MAX_TRIES = 150          # refinements of one candidate shape
TOLERANCES = (0.04, 0.08, 0.15, 0.3, 0.6)   # outline accuracy in pixels
ERROR_BITS = 1.6         # bits per doubling of a prediction error
EDGE_BITS = 6.0          # bits per channel of an edge pixel without any prediction


# ------------------------------------------------------------------ rendering
def _isqrt(v: np.ndarray) -> np.ndarray:
    return np.sqrt(v.astype(np.float64)).astype(np.int64)  # exact below 2**52


def cuts(s: SmoothShape, first: int, last: int):
    """SmoothShape.cuts as arrays."""
    lo, hi = s.y_range()
    y = np.arange(max(first, lo), max(min(last, hi), max(first, lo)))
    p = s.params
    if s.kind == ROUNDED:
        x0, y0, x1, y1, r = p
        d = np.minimum(y - y0, y1 - 1 - y)
        v = np.maximum(2 * (r - d) - 1, 0)
        inset = np.where(d < r, r - ((_isqrt((4 * r * r - v * v) << 8) + 16) >> 5), 0)
        return y, x0 + inset, x1 - inset
    if s.kind == OVAL:
        cx, cy, hw, hh, slant = p
        v = 2 * (y - cy) + 1
        half = (hw * _isqrt((4 * hh * hh - v * v) << 8) + 16 * hh) // (32 * hh)
        mid = cx + ((slant * v + 64) >> 7)
        return y, mid - half, mid + half
    a = np.array(p, dtype=np.int64).reshape(-1, 2)
    b = np.roll(a, -1, axis=0)
    swap = a[:, 1] > b[:, 1]
    a, b = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    start, stop = np.maximum(a[:, 1], first), np.minimum(b[:, 1], last)
    n = np.maximum(stop - start, 0)
    edge = np.repeat(np.arange(len(a)), n)
    y = start[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(n) - n, n)
    dy, dx = (b - a)[edge, 1], (b - a)[edge, 0]
    x = a[edge, 0] + ((2 * y + 1 - 2 * a[edge, 1]) * dx + dy) // (2 * dy)
    order = np.lexsort((x, y))
    y, x = y[order], x[order]
    return y[::2], x[::2], x[1::2]


def coverage(s: SmoothShape, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Coverage 0..256 of the pixels in a window, as smooth._coverage_rows computes it."""
    y, a, b = cuts(s, y0 * UNIT, (y0 + h) * UNIT)
    a, b = (np.clip(v - x0 * UNIT, 0, w * UNIT) for v in (a, b))
    keep = a < b
    row = ((y[keep] >> 4) - y0) * (w + 2)
    size = h * (w + 2)
    out = np.zeros(size, dtype=np.int64)
    for v, sign in ((a[keep], 1), (b[keep], -1)):
        at, f = row + (v >> 4), v & 15
        out += sign * (np.bincount(at, 16 - f, size) + np.bincount(at + 1, f, size)).astype(np.int64)
    return out.reshape(h, w + 2).cumsum(1)[:, :w]


# ------------------------------------------------------------------ the fitter
class SmoothFitter:
    def __init__(self, planes: np.ndarray, bits: int, has_alpha: bool):
        self.planes = planes
        self.work = 0
        self.C, self.H, self.W = planes.shape
        self.bits = bits
        key = np.zeros((self.H, self.W), dtype=np.int64)
        for p in planes:
            key = key << bits | p
        _, key = np.unique(key, return_inverse=True)
        self.areas = label(key.reshape(self.H, self.W) + 1, connectivity=1)
        size = np.bincount(self.areas.ravel())
        size[0] = 0
        self.boxes = ndimage.find_objects(self.areas)
        big = np.flatnonzero(size >= MIN_AREA)
        self.flat = size[self.areas] >= MIN_AREA
        big = big[np.argsort(-size[big], kind="stable")][:MAX_AREAS]
        self.first_pixel = {}
        for i in big.tolist():
            box = self.boxes[i - 1]
            # Resizing leaves faint lines of equal colour along edges. Those are thin.
            if not ndimage.binary_erosion(self.areas[box] == i, np.ones((3, 3))).any():
                continue
            y, x = np.argwhere(self.areas[box] == i)[0]
            self.first_pixel[i] = (box[0].start + y, box[1].start + x)
        # The background is the colour that lines most of the image's border.
        border = np.concatenate((self.areas[0], self.areas[-1], self.areas[:, 0], self.areas[:, -1]))
        along = np.bincount(border, minlength=len(size))
        votes: dict[tuple, float] = {}
        for i in self.first_pixel:
            votes[self._color(i)] = votes.get(self._color(i), 0) + int(along[i]) + size[i] / self.areas.size
        self.background = max(votes, key=votes.get) if votes else (0,) * self.C
        self.layer = SmoothLayer(self.background, [], bits, has_alpha)
        top = (1 << bits) - 1
        if has_alpha:
            scaled = ((planes[:-1] * planes[-1] << 8) + top // 2) // top
            self.want = np.concatenate((scaled, planes[-1:] << 8))
        else:
            self.want = planes << 8
        self.fill = self.layer.premultiplied(self.background)
        self._clear()

    def _clear(self) -> None:
        self.layer.shapes = []
        self.canvas = np.broadcast_to(np.array(self.fill, dtype=np.int64)[:, None, None],
                                      self.planes.shape).copy()

    def _color(self, i: int) -> tuple:
        y, x = self.first_pixel[i]
        return tuple(self.planes[:, y, x].tolist())

    def run(self) -> SmoothLayer | None:
        flat = self.flat
        hard = sum(np.count_nonzero((a != b) & f & g) for a, b, f, g in (
            (self.areas[1:], self.areas[:-1], flat[1:], flat[:-1]),
            (self.areas[:, 1:], self.areas[:, :-1], flat[:, 1:], flat[:, :-1])))
        if np.count_nonzero(~flat) < hard:
            return None  # hardly any soft edges: palette, stamps and hard shapes do better
        # Paint order: whatever encloses more goes first, so holes come after rings.
        extent = {i: int(ndimage.binary_fill_holes(self.areas[self.boxes[i - 1]] == i).sum())
                  for i in self.first_pixel}
        order = sorted(extent, key=lambda i: -extent[i])
        rank = np.full(self.areas.max() + 1, -1)
        rank[order] = np.arange(len(order))
        self.rank = rank[self.areas]             # -1: not flat, an edge pixel
        for r, i in enumerate(order):
            if self.work < MAX_WORK:
                self._fit(r, i)
        return self.layer if self.layer.shapes else None

    # -------------------------------------------------------------- one area
    def _fit(self, r: int, i: int) -> None:
        box = self.boxes[i - 1]
        y0, x0 = max(0, box[0].start - 4), max(0, box[1].start - 4)
        y1, x1 = min(self.H, box[0].stop + 4), min(self.W, box[1].stop + 4)
        win = np.s_[y0:y1, x0:x1]
        color = self._color(i)
        fill = np.array(self.layer.premultiplied(color), dtype=np.int64)[:, None, None]
        want, canvas = self.want[(slice(None), *win)], self.canvas[(slice(None), *win)]
        rank = self.rank[win]
        inside = rank == r
        if (np.abs(canvas - fill).max(0)[inside] < 128).mean() > 0.5:
            return  # already there
        others = (rank >= 0) & ~inside
        cover = inside.astype(np.float64)
        ignore = rank > r
        near = np.zeros_like(inside)
        if others.any():
            to_me = ndimage.distance_transform_edt(~inside)
            to_other, at = ndimage.distance_transform_edt(~others, return_indices=True)
            # Not the edges between two other areas that happen to be close.
            edge = (rank < 0) & (to_me < 5) & (to_me < to_other + 1.5)
            base = want[:, at[0], at[1]]
            step = fill - base
            blend = ((want - base) * step).sum(0) / np.maximum((step * step).sum(0), 1)
            under = rank[at[0], at[1]] > r       # borders something painted later
            cover = np.where(edge, np.where(under, 1.0, np.clip(blend, 0, 1)), cover)
            # Areas nothing could be fitted to stay wrong; that is not this shape's fault.
            lost = others & (rank < r) & (np.abs(canvas - want).max(0) >= 128)
            ignore |= lost | (rank < 0) & (under | lost[at[0], at[1]])
            hard = others & (to_me <= 1) & (rank < r)
            near = edge & ~under | hard
        else:
            cover[(rank < 0)] = 1.0
        solid = ndimage.binary_fill_holes(cover > 0.5)
        lab, n = ndimage.label(solid)
        if n > 1:  # keep the piece the area is in
            solid = lab == np.bincount(lab[inside], minlength=n + 1)[1:].argmax() + 1
        cover = np.where(solid, np.maximum(cover, ndimage.binary_erosion(solid)), np.minimum(cover, 0.5))
        budget = np.count_nonzero(near) * self.C * EDGE_BITS

        scale = ERROR_BITS / math.log(2)
        care = ~ignore

        def error(s: SmoothShape) -> float:
            self.work += care.size + 5000  # the fixed cost of a call
            c = coverage(s, x0, y0, x1 - x0, y1 - y0)
            painted = canvas + ((fill - canvas) * c >> 8)
            diff = np.abs(painted - want)[:, care]
            return float(np.log1p(diff / 256.0).sum()) * scale

        best = (budget, None)
        for s, steps in self._candidates(cover, solid, ignore, x0, y0, color):
            e = error(s)
            if steps and e < 4 * budget + 200:
                e, s = self._refine(s, e, error, steps)
            total = e + self._shape_bits(s)
            if total < best[0]:
                best = (total, s)
        if best[1] is not None:
            s = best[1]
            self.layer.shapes.append(s)
            c = coverage(s, x0, y0, x1 - x0, y1 - y0)
            canvas += (fill - canvas) * c >> 8

    @staticmethod
    def _shape_bits(s: SmoothShape) -> float:
        if s.kind != OUTLINE:
            return 70.0
        d = np.abs(np.diff(np.array(s.params).reshape(-1, 2), axis=0))
        return 50.0 + float((2.0 + np.log2(1 + d)).sum())

    @staticmethod
    def _valid(s: SmoothShape) -> bool:
        p = s.params
        if s.kind == ROUNDED:
            return p[2] > p[0] and p[3] > p[1] and 0 <= 2 * p[4] <= min(p[2] - p[0], p[3] - p[1])
        return s.kind == OUTLINE or (p[2] > 0 and p[3] > 0)

    def _refine(self, s, e, error, steps):
        """Coordinate descent on the error, with shrinking steps.

        Tiny gains do not count: an oval stretched towards a straight edge would
        keep finding them.
        """
        tries = MAX_TRIES
        for step in steps:
            for _ in range(4):
                before = e
                for i in range(len(s.params)):
                    for d in (step, -step):
                        while tries > 0:
                            p = list(s.params)
                            p[i] += d
                            t = SmoothShape(s.kind, s.color, p)
                            if not self._valid(t):
                                break
                            tries -= 1
                            et = error(t)
                            if et > e - 0.5:
                                break
                            e, s = et, t
                if e > 0.98 * before:
                    break
        return e, s

    def _candidates(self, cover, solid, ignore, x0, y0, color):
        contours = find_contours(np.pad(cover, 1), 0.5)
        if not contours:
            return
        contour = max(contours, key=len)
        # Row/column of padded pixel centres -> x/y in pixels.
        pts = contour[:, ::-1] - 0.5 + np.array([x0, y0])
        cell = np.clip(np.rint(contour - 1).astype(int), 0, np.array(solid.shape) - 1)
        hidden = ignore[cell[:, 0], cell[:, 1]]
        seen = pts[~hidden] if np.count_nonzero(~hidden) > 8 else pts
        lo, hi = seen.min(0), seen.max(0)
        w, h = hi - lo
        area = float(np.where(solid, cover, 0).sum())

        def units(v):
            return [int(round(q * UNIT)) for q in v]

        r = math.sqrt(max(0.0, w * h - area) / (4 - math.pi))
        radii = {0.0, min(r, w / 2, h / 2)}
        if len(seen) < len(pts):  # the area is not known: use the corners' distance instead
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                corner = np.where(np.array([sx, sy]) > 0, lo, hi)
                gap = float(((seen - corner) * (sx, sy)).sum(1).min())
                radii.add(min(max(gap, 0.0) / (2 - math.sqrt(2)), w / 2, h / 2))
        for radius in sorted(radii):
            s = SmoothShape(ROUNDED, color, units((*lo, *hi, radius)))
            if s.params[4] * 2 > min(s.params[2] - s.params[0], s.params[3] - s.params[1]):
                s = SmoothShape(ROUNDED, color, (*s.params[:4], max(0, s.params[4] - 1)))
            if self._valid(s):
                yield s, (8, 2, 1)
        oval = _fit_oval(seen)
        if oval is not None:
            s = SmoothShape(OVAL, color, units(oval[:4]) + [int(round(oval[4] * 64))])
            if self._valid(s) and max(map(abs, s.params)) < 1 << 18:
                yield s, (4, 1)
        # Where the outline runs along something painted later, a straight line
        # underneath will do: keep only the ends of such stretches.
        middle = hidden & np.roll(hidden, 1) & np.roll(hidden, -1)
        middle[[0, -1]] = False
        lines = [pts] if not middle.any() else [pts[~middle], pts]
        tried = set()
        for line, tol in ((line, tol) for line in lines for tol in TOLERANCES):
            q = np.rint(approximate_polygon(line, tol) * UNIT).astype(int)
            if len(q) > 1 and (q[0] == q[-1]).all():
                q = q[:-1]
            if 3 <= len(q) <= MAX_POINTS and len(q) not in tried:
                tried.add(len(q))
                yield SmoothShape(OUTLINE, color, q.ravel().tolist()), (4, 1) if len(q) <= 8 else ()


def _fit_oval(pts: np.ndarray):
    """(cx, cy, half width, half height, slant) of the best conic, or None.

    Points that disagree most are dropped, so a partly hidden oval still fits.
    """
    mid, size = pts.mean(0), max(1e-6, np.ptp(pts, axis=0).max() / 2)
    q = (pts - mid) / size
    for _ in range(8):
        if len(q) < 12:
            return None
        x, y = q.T
        M = np.column_stack((x * x, x * y, y * y, x, y))
        a, b, c, d, e = np.linalg.lstsq(M, np.ones(len(q)), rcond=None)[0]
        det = 4 * a * c - b * b
        if det <= 1e-9 or a <= 0:
            return None
        cx, cy = (b * e - 2 * c * d) / det, (b * d - 2 * a * e) / det
        k = 1 + a * cx * cx + b * cx * cy + c * cy * cy
        if k <= 0:
            return None
        off = np.abs(np.sqrt(np.maximum(a * (x - cx) ** 2 + b * (x - cx) * (y - cy) + c * (y - cy) ** 2, 0) / k) - 1)
        limit = max(0.004, np.quantile(off, 0.85))
        if off.max() <= limit:
            break
        q = q[off <= limit]
    return (cx * size + mid[0], cy * size + mid[1], math.sqrt(k / a) * size,
            math.sqrt(4 * a * k / det) * size, -b / (2 * a))


def find_smooth(planes: list[np.ndarray], bits: int, has_alpha: bool) -> SmoothLayer | None:
    return SmoothFitter(np.stack(planes), bits, has_alpha).run()
