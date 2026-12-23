"""Finding repeated pictures: letters, icons, tiles (encoder only).

Two finders, because repeats come in two forms:

* glyphs: small connected drawings on a flat surrounding, such as text;
* tiles: square blocks on a regular grid, such as pixel art and sprite maps.

``price`` is what a pixel of detail costs in bits. Both return groups, one per stamp, of its uses as (x, y, picture), and the image
with the stamped pixels painted over, for later finders and shape fitting.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage
from skimage.measure import label

from .shapes import MAX_STAMP, Stamps

FLAT_AREA = 150          # an equal-valued region this large is a surface, not a detail
PLACEMENT_BITS = 12      # rough price of placing a stamp
STAMP_BITS = 14          # rough extra price of having it in the sheet


def find_glyphs(plane: np.ndarray, price: float, colors: np.ndarray, core: float):
    """Repeated small drawings.

    Antialiased letters often touch through faint pixels. So a drawing is found
    by its core, the pixels with more than ``core`` of the contrast around, and
    faint pixels go to the nearest core. Drawings with equal cores share one
    stamp, a per-pixel majority vote; what differs is left to the residual.
    ``colors`` holds the channels of each palette entry (channels, entries).
    """
    regions = label(plane + 1, connectivity=1)
    small = np.bincount(regions.ravel())[regions] < FLAT_AREA
    if not small.any() or small.all():
        return None
    near = ndimage.distance_transform_edt(small, return_distances=False, return_indices=True)
    around = plane[near[0], near[1]]  # the surface each detail pixel lies on
    ink = np.abs(colors[:, plane] - colors[:, around]).max(0) * small
    joined, n = ndimage.label(small, structure=np.ones((3, 3)))
    peak = np.concatenate(([0], ndimage.maximum(ink, joined, np.arange(1, n + 1))))
    strong = small & (ink > core * peak[joined])
    cores, _ = ndimage.label(strong, structure=np.ones((3, 3)))
    dist, near = ndimage.distance_transform_edt(~strong, return_indices=True)
    owner = np.where(small & (dist <= 2), cores[near[0], near[1]], 0)

    H, W = plane.shape
    seen = defaultdict(list)
    for i, box in enumerate(ndimage.find_objects(cores), 1):
        y0, x0 = max(box[0].start - 1, 0), max(box[1].start - 1, 0)
        y1, x1 = min(box[0].stop + 1, H), min(box[1].stop + 1, W)
        if max(y1 - y0, x1 - x0) > MAX_STAMP:
            continue
        window = np.s_[y0:y1, x0:x1]
        shape = cores[window] == i
        seen[shape.shape, shape.tobytes()].append((x0, y0, np.where(owner[window] == i, plane[window] + 1, 0)))
    filled = plane.copy()
    keep = []
    for uses in seen.values():
        if len(uses) < 2:
            continue
        cells = np.stack([c for _, _, c in uses])
        votes = np.sort(cells, axis=0)
        cell = votes[len(uses) // 2]  # the median is the majority wherever there is one
        wrong = np.count_nonzero(cells != cell)
        bits = np.count_nonzero(cell) * price
        if (len(uses) - 1) * bits - wrong * price > len(uses) * PLACEMENT_BITS + STAMP_BITS:
            keep.append([(x, y, cell) for x, y, _ in uses])
            for x, y, _ in uses:
                window = np.s_[y:y + cell.shape[0], x:x + cell.shape[1]]
                filled[window] = np.where(cell > 0, around[window], filled[window])
    return (keep, filled) if keep else None


def find_tiles(plane: np.ndarray, price: float):
    best = None
    for size in (32, 16, 8):
        h, w = (n // size * size for n in plane.shape)
        if not h or not w:
            continue
        blocks = (plane[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2)
                  .reshape(-1, size * size))
        u, first, inverse, count = np.unique(blocks, axis=0, return_index=True, return_inverse=True,
                                             return_counts=True)
        busy = (np.diff(u, axis=1) != 0).sum(1)
        good = np.array([_pays(c, b * price) for c, b in zip(count.tolist(), busy.tolist())])
        gain = ((count - 1) * busy)[good].sum()
        if good.any() and (best is None or gain > 1.1 * best[0]):
            best = (gain, size, w // size, u, inverse.ravel(), good)
    if best is None:
        return None
    _, size, across, u, inverse, good = best
    uses = defaultdict(list)
    filled = plane.copy()
    background = np.bincount(plane.ravel()).argmax()
    for at, tile in enumerate(inverse.tolist()):
        if good[tile]:
            y, x = (v * size for v in divmod(at, across))
            uses[tile].append((x, y, u[tile].reshape(size, size) + 1))
            filled[y:y + size, x:x + size] = background
    return list(uses.values()), filled


def _pays(count: int, bits: float) -> bool:
    """Is a stamp cheaper than coding ``bits`` again for every repeat?"""
    return count > 1 and (count - 1) * bits > count * PLACEMENT_BITS + STAMP_BITS


def build_stamps(groups) -> Stamps:
    """Lay out the sheet and order the placements like text is read."""
    groups = sorted(groups, key=lambda uses: (uses[0][2].shape, -len(uses)))
    width = max(uses[0][2].shape[1] for uses in groups)
    sheet = np.concatenate([np.pad(uses[0][2], ((0, 0), (0, width - uses[0][2].shape[1]))) for uses in groups])
    sizes = [(uses[0][2].shape[1], uses[0][2].shape[0]) for uses in groups]
    placed = sorted((y + cell.shape[0], x, g) for g, uses in enumerate(groups) for x, y, cell in uses)
    # Reading order: lines of stamps whose bottoms are close, left to right.
    lines: list[list] = []
    for bottom, x, g in placed:
        if lines and bottom - lines[-1][0][0] <= max(2, sizes[lines[-1][0][2]][1] // 2):
            lines[-1].append((bottom, x, g))
        else:
            lines.append([(bottom, x, g)])
    places = [(g, x, bottom - sizes[g][1]) for line in lines
              for bottom, x, g in sorted(line, key=lambda p: p[1])]
    return Stamps(sizes, places, sheet.tolist())
