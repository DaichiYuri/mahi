"""Finding a shape layer (encoder only; needs numpy, scipy and scikit-image).

Grown out of shapedetection3.py. The canvas starts as the most common value.
Then, repeatedly:

1. Mark every pixel the canvas gets wrong (the residual).
2. Split the wrong pixels into connected groups of equal value.
3. For each group, largest first, fit a rectangle, circle, ellipse and polygons.
4. Paint the best one if it saves more bits than it costs to store, either on
   top of the earlier shapes or underneath them (for partly hidden shapes).

Shapes may spill over pixels of other values. Those pixels become residual, and
the next round fits shapes to them in turn. The loop stops when a round finds
nothing that pays.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours, label

from .shapes import (ANGLE_BITS, CIRCLE, ELLIPSE, MAX_VERTICES, POLYGON, RECT, SUB, Shape,
                     ShapeLayer, _split, shape_bits)

MAX_ROUNDS = 6
MAX_GROUPS = 1500        # largest groups tried per round
MIN_GROUP_PIXELS = 6
PATIENCE = 150           # give up on a round after this many groups in a row fail
MIN_FIXED = 0.3          # refine only starts that fix this share of their group
TOLERANCES = (0.5, 0.8, 1.2, 1.8, 2.6, 4.0)


# ------------------------------------------------------------------ cost score
class CostModel:
    """Estimated bits the modular coder spends on a residual plane.

    A flat area is almost free however large it is; the bits go to pixels where
    something changes. So each pixel is put in one of four classes from its
    already-coded neighbours, and a class costs its empirical entropy:

    0. neighbours all equal, and the pixel matches them
    1. neighbours all equal, but the pixel differs (an edge starts)
    2. neighbours differ, and the pixel matches the left or upper one
    3. neighbours differ, and the pixel matches neither
    """

    def __init__(self, plane: np.ndarray):
        n = np.bincount(self.classes(plane, 0).ravel(), minlength=4) + 1.0
        flat, busy = n[0] + n[1], n[2] + n[3]
        # A changed value must also be spelled out.
        novel = math.log2(max(2, len(np.unique(plane))))
        self.bits = np.array([-math.log2(n[0] / flat), -math.log2(n[1] / flat) + novel,
                              -math.log2(n[2] / busy) + 0.5, -math.log2(n[3] / busy) + novel])

    @staticmethod
    def classes(p: np.ndarray, pad_value: int) -> np.ndarray:
        q = np.pad(p, ((1, 0), (1, 1)), constant_values=pad_value)
        c, w, n = q[1:, 1:-1], q[1:, :-2], q[:-1, 1:-1]
        nw, ne = q[:-1, :-2], q[:-1, 2:]
        flat = (w == n) & (n == nw) & (n == ne)
        hit = (c == w) | (c == n)
        return np.where(flat, np.where(hit, 0, 1), np.where(hit, 2, 3))

    def cost(self, plane: np.ndarray) -> float:
        return float(np.bincount(self.classes(plane, 0).ravel(), minlength=4) @ self.bits)


# ------------------------------------------------------------------ fitting
def shape_mask(s: Shape, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Pixels of ``s`` inside a window (the same rasteriser the decoder uses)."""
    m = np.zeros((h, w), dtype=bool)
    for y, a, b in s.spans(x0 + w, y0 + h):
        if y >= y0 and b > x0:
            m[y - y0, max(a - x0, 0):b - x0] = True
    return m


class ShapeFitter:
    def __init__(self, plane: np.ndarray):
        self.target = plane
        self.h, self.w = plane.shape
        self.value_bits = max(1, int(plane.max()).bit_length())
        self.coord_bits = max(self.w, self.h).bit_length()
        self.background = int(np.bincount(plane.ravel()).argmax())
        self.canvas = np.full_like(plane, self.background)
        self.covered = np.zeros(plane.shape, dtype=bool)  # by any shape so far
        self.shapes: list[Shape] = []  # bottom to top
        self.last_size: dict[int, tuple] = {}

    def run(self) -> list[ShapeLayer]:
        """The shape layer as it stood after each round that added shapes."""
        layers = []
        for _ in range(MAX_ROUNDS):
            if not self._round():
                break
            layers.append(ShapeLayer(self.background, list(self.shapes), self.value_bits, self.coord_bits))
        return layers

    def _round(self) -> int:
        """One pass over the current residual; returns how many shapes it added."""
        self.model = CostModel(self.target - self.canvas)
        groups = label(np.where(self.canvas != self.target, self.target + 1, 0), connectivity=1)
        sizes = np.bincount(groups.ravel())
        sizes[0] = 0
        boxes = ndimage.find_objects(groups)
        order = [i for i in np.argsort(-sizes, kind="stable")[:MAX_GROUPS] if sizes[i] >= MIN_GROUP_PIXELS]
        added = failures = 0
        for i in order:
            if self._fit_group(groups, i, boxes[i - 1]):
                added += 1
                failures = 0
            else:
                failures += 1
                if failures == PATIENCE:
                    break
        return added

    def _fit_group(self, groups, i: int, box) -> bool:
        ys, xs = box
        mask = np.pad(groups[box] == i, 1)
        value = int(self.target[box][mask[1:-1, 1:-1]][0])
        best_gain, best = 0.0, None
        for s in self._candidates(mask, xs.start - 1, ys.start - 1, value):
            for under, gain in self._gains(s):
                if gain > best_gain:
                    best_gain, best = gain, (s, under)
        if best is None:
            return False
        self._paint(*best)
        return True

    # -------------------------------------------------------------- scoring
    def _window(self, s: Shape):
        """The shape's bounding box plus the pixels whose context it affects."""
        if s.kind == RECT:
            x, y, w, h = s.params
            x1, y1 = x + w, y + h
        elif s.kind == POLYGON:
            x, y = min(s.params[::2]), min(s.params[1::2])
            x1, y1 = max(s.params[::2]) + 1, max(s.params[1::2]) + 1
        else:
            r = max(s.params[2:4] if s.kind == ELLIPSE else s.params[2:3])
            x, y = (s.params[0] - r) // SUB, (s.params[1] - r) // SUB
            x1, y1 = (s.params[0] + r) // SUB + 1, (s.params[1] + r) // SUB + 1
        return max(0, x - 2), max(0, y - 2), min(self.w, x1 + 2), min(self.h, y1 + 2)

    def _gains(self, s: Shape):
        """(under, bits saved) for painting ``s`` on top of or under the others.

        Bits saved = residual cost before - residual cost after - shape cost.
        """
        x0, y0, x1, y1 = self._window(s)
        target, canvas = self.target[y0:y1, x0:x1], self.canvas[y0:y1, x0:x1]
        m = shape_mask(s, x0, y0, x1 - x0, y1 - y0)
        free = m & ~self.covered[y0:y1, x0:x1]
        budget = (self.model.cost(target - canvas)
                  - shape_bits(s, self.value_bits, self.coord_bits, self.last_size))
        yield False, budget - self.model.cost(target - np.where(m, s.value, canvas))
        if free.any() and not np.array_equal(free, m):
            yield True, budget - self.model.cost(target - np.where(free, s.value, canvas))

    def _wrong(self, s: Shape) -> int:
        """Change in the number of wrong pixels if ``s`` were painted on top of
        or under the earlier shapes, whichever is better."""
        x0, y0, x1, y1 = self._window(s)
        m = shape_mask(s, x0, y0, x1 - x0, y1 - y0)
        target, canvas = self.target[y0:y1, x0:x1][m], self.canvas[y0:y1, x0:x1][m]
        change = (target != s.value).astype(np.int8) - (target != canvas)
        free = ~self.covered[y0:y1, x0:x1][m]
        return min(int(change.sum()), int(change[free].sum()))

    def _paint(self, s: Shape, under: bool) -> None:
        for y, a, b in s.spans(self.w, self.h):
            if under:
                self.canvas[y, a:b][~self.covered[y, a:b]] = s.value
            else:
                self.canvas[y, a:b] = s.value
            self.covered[y, a:b] = True
        self.shapes.insert(0 if under else len(self.shapes), s)
        if s.kind != POLYGON:
            self.last_size[s.kind] = _split(s)[1]

    # -------------------------------------------------------------- candidates
    def _candidates(self, mask, ox: int, oy: int, value: int):
        h, w = mask.shape[0] - 2, mask.shape[1] - 2
        self.group_size = int(mask.sum())
        yield Shape(RECT, value, (ox + 1, oy + 1, w, h))
        solid = ndimage.binary_fill_holes(mask)
        area = int(solid.sum())
        if area == w * h:
            return  # exactly a rectangle, possibly with holes
        if min(w, h) >= 3:
            yield from self._round_shapes(solid, ox, oy, w, h, area, value)
        yield from self._polygons(solid, ox, oy, value)

    def _round_shapes(self, solid, ox, oy, w, h, area, value):
        ys, xs = np.nonzero(solid)
        cx, cy = xs.mean(), ys.mean()
        x0, y0 = ox + 1, oy + 1
        if 0.5 < w / h < 2:
            # From the area (robust to noise) and from the box (robust to occlusion).
            starts = [(cx + ox, cy + oy, math.sqrt(area / math.pi)),
                      (x0 + (w - 1) / 2, y0 + (h - 1) / 2, max(w, h) / 2)]
            yield self._refine_best(CIRCLE, value, starts, (4, 2, 1))
        fit = _circle_from_outline(solid)
        if fit is not None:
            yield self._refine_best(CIRCLE, value, [(fit[0] + ox, fit[1] + oy, fit[2])], (4, 2, 1))
        cov = np.cov(np.vstack((xs, ys))) + np.eye(2) * 1e-9
        val, vec = np.linalg.eigh(cov)
        a, b = 2 * math.sqrt(val[1]), 2 * math.sqrt(max(val[0], 1e-9))
        steps = 1 << ANGLE_BITS
        k = round(math.atan2(vec[1, 1], vec[0, 1]) / math.pi * steps) % steps
        starts = [(cx + ox, cy + oy, a, b, k)]
        if area > 0.7 * w * h:
            starts.append((x0 + (w - 1) / 2, y0 + (h - 1) / 2, w / 2, h / 2, 0))
        yield self._refine_best(ELLIPSE, value, starts, (4, 2, 1))

    def _refine_best(self, kind, value, starts, steps) -> Shape:
        best = None
        for st in starts:
            params = [max(0, round(v * SUB)) for v in st[:4]] + [round(v) for v in st[4:]]
            s = self._refine(Shape(kind, value, self._clamp(kind, params)), steps)
            if best is None or s[0] < best[0]:
                best = s
        return best[1]

    def _clamp(self, kind, p):
        top = (1 << (self.coord_bits + 2)) - 1
        p = [min(max(v, 0), top) for v in p]
        for i in ((2,) if kind == CIRCLE else (2, 3) if kind == ELLIPSE else ()):
            p[i] = max(1, p[i])
        if kind == ELLIPSE:
            p[4] %= 1 << ANGLE_BITS
        return p

    def _refine(self, s: Shape, steps):
        """Coordinate descent on the number of wrong pixels."""
        best = self._wrong(s)
        if best > -MIN_FIXED * self.group_size:
            return best, s
        for step in steps:
            improved, rounds = True, 0
            while improved and rounds < 6:
                improved = False
                rounds += 1
                for i in range(len(s.params)):
                    for d in (-step, step):
                        p = list(s.params)
                        p[i] += d
                        if s.kind == POLYGON:
                            if not 0 <= p[i] < (self.h if i & 1 else self.w):
                                continue
                        else:
                            p = self._clamp(s.kind, p)
                        t = Shape(s.kind, s.value, p)
                        wrong = self._wrong(t)
                        if wrong < best:
                            best, s, improved = wrong, t, True
        return best, s

    def _polygons(self, solid, ox, oy, value):
        # Level just below 1 puts the contour on the centres of the edge pixels.
        contours = find_contours(solid.astype(float), 0.999, fully_connected="high")
        if not contours:
            return
        contour = max(contours, key=len)
        seen = set()
        for tol in TOLERANCES:
            pts = np.rint(approximate_polygon(contour, tol)).astype(int)
            verts = []
            for y, x in pts.tolist():
                p = (min(max(x + ox, 0), self.w - 1), min(max(y + oy, 0), self.h - 1))
                if not verts or verts[-1] != p:
                    verts.append(p)
            if len(verts) > 1 and verts[0] == verts[-1]:
                verts.pop()
            if not 3 <= len(verts) <= MAX_VERTICES or tuple(verts) in seen:
                continue
            seen.add(tuple(verts))
            s = Shape(POLYGON, value, [c for v in verts for c in v])
            yield s
            if len(verts) <= 8:
                yield self._refine(s, (1,))[1]


def _circle_from_outline(solid: np.ndarray):
    """Least-squares circle through the outline, dropping points that disagree.

    Finds circles that are partly hidden, where area and bounding box mislead.
    """
    edge = solid & ~ndimage.binary_erosion(solid)
    ys, xs = (v.astype(float) for v in np.nonzero(edge))
    for _ in range(12):
        if len(xs) < 6:
            return None
        A = np.column_stack((xs, ys, np.ones_like(xs)))
        c = np.linalg.lstsq(A, xs * xs + ys * ys, rcond=None)[0]
        cx, cy = c[0] / 2, c[1] / 2
        r2 = c[2] + cx * cx + cy * cy
        if r2 <= 0:
            return None
        r = math.sqrt(r2)
        err = np.abs(np.hypot(xs - cx, ys - cy) - r)
        limit = max(1.0, np.quantile(err, 0.85))
        if err.max() <= limit:
            break
        keep = err <= limit
        xs, ys = xs[keep], ys[keep]
    return (cx, cy, r) if r < 2 * max(solid.shape) else None


def find_shapes(rows: list[list[int]]) -> list[ShapeLayer]:
    """Fit shapes to one channel of non-negative integers.

    Returns one candidate layer per round, each extending the one before. The
    fitter's score is an estimate, so the encoder tries them all for real.
    """
    return ShapeFitter(np.array(rows, dtype=np.int32)).run()
