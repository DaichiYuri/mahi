"""Top-level lossless encoder: pixels -> .mahi (or plain .jxl) codestream.

The file it writes is a bare codestream:

    FF 4D                         signature (FF 0A for plain JPEG XL)
    SizeHeader, ImageMetadata     (xyb_encoded = false: samples stored as-is)
    CustomTransformData           (all default)
    FrameHeader                   one modular frame, no loop filters
    TOC                           sizes of the frame's sections
    sections                      LfGlobal | LfGroups | HfGlobal | PassGroups

LfGlobal holds the MA tree, the histograms and the global modular stream:
the transform list (layers, Palette or RCT) and every channel that fits in
one 1024x1024 group. Larger channels are split into such groups, each a
small modular stream in its own PassGroup section, all sharing the global
tree and histograms.

A .mahi file may add a smooth layer (:mod:`mahi.smooth`) as the first transform
and a layer of stamps and shapes (:mod:`mahi.shapes`) as the last, after the
palette. The frame is planned with and without them and the smallest result is
kept. ARCHITECTURE.md explains the whole codec.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .bitstream import BitWriter
from .decoder import JxlImage
from .entropy_encode import EntropyEncoder
from .fields import Val, BitsOffset, write_u32
from .frame_header import FrameHeader, FrameDimensions, write_toc
from .headers import (CODESTREAM_SIGNATURE, MAHI_SIGNATURE, MIXED_SIGNATURE, BitDepth, ColorEncoding, ExtraChannelInfo,
                      ImageMetadata, COLORSPACE_GRAY, EC_ALPHA, write_size_header,
                      write_custom_transform_data)
from .libjxl import libjxl_encode
from .mixing import GRAPHICS, PHOTO, few_colors, worth_as_photo, worth_mixing, write_mixed
from .modular.encode import ALL_PREDICTORS, EncChannel, Unit, copying_trees, learn_trees
from .modular.forward import best_rct, forward_palette, forward_rct, palette_orders, rct_transform
from .modular.predict import WEIGHTED, WP_PROPERTY, WeightedHeader
from .modular.transforms import SHAPES, Transform
from .modular.tree import tree_tokens, NUM_TREE_CONTEXTS
from .shapes import ShapeLayer

GROUP_SHIFT = 3    # 1024x1024 groups, the largest: fewer borders that break prediction
MAX_PALETTE = 4096
MAX_PLACES = 60000
FINALISTS = 3
GLYPH_CORES = (0.0, 0.35, 0.6)  # contrast that separates touching letters, tried in turn
REORDER_WITHIN = 1.3  # try other palette orders for plans this close to the best
GRAPHICS_WIN = 0.7   # coded as graphics, this much below a quick look at the rest: nothing else is tried
MIXING_WINS = 0.95   # either kind of context mixing: skip the full search
REFINE_WITHIN = 1.05  # polish the plans that are this close to the best
WP_TRIED = (2, 4)  # weighted predictor settings (WP_MODES) besides the default; 1 and 3 add 0.03%
SURE_PALETTE = 64  # with at most this many colours, do not even try without
DIRECT_GAIN = 0.8  # full effort helps colour channels this much more than palette indices
HOPELESS = 1.25    # skip shapes if palette coding is this much bigger than direct coding


def encode(image: JxlImage, **options) -> bytes:
    """Losslessly encode ``image`` and return the file's bytes.

    Takes the options of :func:`encode_own`, plus ``libjxl``: None also encodes
    with libjxl if it is installed and keeps that when it is smaller, False never
    does. libjxl is skipped when ``shapes`` or ``palette`` is forced.
    """
    return encode_with_info(image, **options)[0]


def encode_with_info(image: JxlImage, libjxl: bool | None = None, **options) -> tuple[bytes, str]:
    """Like :func:`encode`, but also says who made the file: "mahi", "mixing", "photo"
    or "libjxl"."""
    data = encode_own(image, **options)
    who = "mahi" if data[:2] != MIXED_SIGNATURE else "photo" if data[2] >> 4 == PHOTO else "mixing"
    if libjxl is None and not options.get("shapes") and options.get("palette") is None:
        other = libjxl_encode(image, options.get("effort", 2), below=len(data))
        if other is not None:
            signature = CODESTREAM_SIGNATURE if options.get("jxl") else MAHI_SIGNATURE
            return signature + other[2:], "libjxl"
    return data, who


def encode_own(image: JxlImage, effort: int = 2, palette: bool | None = None,
               shapes: bool | None = None, jxl: bool = False, mixing: bool | None = None) -> bytes:
    """Encode with this package's own encoder only.

    ``effort`` 1 learns a small tree for one predictor, 2 a deep tree with the
    weighted predictor, and 3 tries more predictors and learns from more pixels.
    ``palette`` forces the palette transform on or off (default: whatever is
    smaller).
    ``shapes`` None keeps the shape layer only if it makes the file smaller,
    False never tries it, and True keeps it even if it is bigger.
    ``jxl`` writes a standard JPEG XL file, which cannot hold shapes.
    ``mixing`` None also tries context mixing (graphics.py and photo.py) and keeps
    the smallest file, True uses nothing else, and False never does. It is slow to decode.
    By default it is skipped at effort 1 and when ``palette`` or ``shapes`` is forced.
    """
    if mixing and (jxl or palette is not None or shapes):
        raise ValueError("context mixing cannot be combined with jxl, palette or shapes")
    if mixing:
        return min((write_mixed(image, method=m) for m in (GRAPHICS, PHOTO)), key=len)
    if mixing is False or effort == 1 or jxl or palette is not None or shapes:
        return _encode_modular(image, effort, palette, shapes, jxl)
    best = write_mixed(image) if worth_mixing(image) else None

    def settled(quick: float) -> bool:
        """Is a full search pointless, when a quick look promises ``quick`` bytes?"""
        nonlocal best
        if best and effort == 2 and len(best) < GRAPHICS_WIN * quick:
            return True
        if worth_as_photo(image):
            best = write_mixed(image, len(best) if best else float("inf"), PHOTO) or best
        return best is not None and effort == 2 and len(best) < MIXING_WINS * quick

    data = _encode_modular(image, effort, palette, shapes, jxl, settled)
    return min((d for d in (best, data) if d), key=len)


def _encode_modular(image: JxlImage, effort: int, palette: bool | None, shapes: bool | None, jxl: bool,
                    settled=None) -> bytes | None:
    """Encode with JPEG XL's tools and the shape layers.

    Returns None if ``settled`` says so, given the bytes that a quick look promises.
    """
    if effort not in (1, 2, 3):
        raise ValueError("effort must be 1, 2 or 3")
    w, h = image.width, image.height
    nc = image.num_color_channels
    if nc not in (1, 3):
        raise ValueError("images must have 1 (grey) or 3 (RGB) colour channels")
    nch = image.num_channels
    if nch - nc not in (0, 1):
        raise ValueError("at most one extra (alpha) channel is supported")
    bits = image.bits_per_sample
    if not 1 <= bits <= 16:
        raise ValueError("bits_per_sample must be between 1 and 16")
    planes = [np.array(p, dtype=np.int64) for p in image.planes]
    if any(p.shape != (h, w) for p in planes):
        raise ValueError("plane size does not match width/height")
    if any(p.min() < 0 or p.max() >= 1 << bits for p in planes):
        raise ValueError(f"sample out of range for {bits}-bit image")

    bw = BitWriter()
    bw.append_bytes(CODESTREAM_SIGNATURE if jxl else MAHI_SIGNATURE)

    # ---- image headers ----------------------------------------------------
    write_size_header(bw, w, h)
    meta = ImageMetadata(
        bit_depth=BitDepth(False, bits),
        modular_16bit_sufficient=bits <= 12,
        extra_channels=[ExtraChannelInfo(EC_ALPHA, BitDepth(False, bits))] if nch > nc else [],
        xyb_encoded=False,
        color_encoding=ColorEncoding() if nc == 3 else ColorEncoding(color_space=COLORSPACE_GRAY),
    )
    meta.write(bw)
    write_custom_transform_data(bw)
    bw.zero_pad_to_byte()

    # ---- frame header -------------------------------------------------------
    FrameHeader.write_lossless_modular(bw, num_extra=nch - nc, group_size_shift=GROUP_SHIFT)
    fh = FrameHeader(width=w, height=h, group_size_shift=GROUP_SHIFT)
    dim = FrameDimensions(fh)

    # ---- candidates: rank all with quick trees, finish the best few ---------
    ranked = _candidates(planes, [], nc, dim, palette, shapes, jxl)
    if not jxl and shapes is None and bits == 8 and max(w, h) < 1 << 14:
        from .smoothfit import find_smooth
        layer = find_smooth(planes, bits, nch > nc)
        if layer is not None:
            left = [p - np.array(c, dtype=np.int64) for p, c in zip(planes, layer.paint(w, h))]
            before = [Transform(SHAPES, layer=layer)]
            plain = min(c[0] for c in _candidates(planes, [], nc, dim, palette, False, jxl))
            # Looking for stamps and hard shapes on top is slow: only if it helped.
            ranked += _candidates(left, before, nc, dim, palette, False, jxl, below=plain)
    ranked.sort(key=lambda c: c[0])
    if effort == 1:
        return ranked[0][1](1).write(bw)
    if settled is not None and settled(ranked[0][0] / 8):
        return None
    finalists = ranked[:FINALISTS]
    # The quick look knows nothing of copies, which mostly help the plain palette.
    finalists += [c for c in ranked[FINALISTS:] if c[2]]
    plans = [c[1](effort) for c in finalists]
    limit = REORDER_WITHIN * min(p.bits for p in plans)
    plans = [min([p] + [c[1](effort, order) for order in c[3]], key=lambda q: q.bits) if p.bits < limit else p
             for p, c in zip(plans, finalists)]
    limit = REFINE_WITHIN * min(p.bits for p in plans)
    plans = [p.refine() for p in plans if p.bits < limit]
    if effort == 3 or few_colors(image):  # rarely helps photos
        plans += [p.variant(predictors=ALL_PREDICTORS).refine() for p in plans]
    best = min(plans, key=lambda p: p.bits)
    if best.uses_wp():
        best = min([best] + [best.variant(wp=m).refine() for m in WP_TRIED], key=lambda p: p.bits)
    return best.write(bw)


def _candidates(planes, before, nc: int, dim: FrameDimensions, palette, shapes, jxl, below=None):
    """Ways to code ``planes``, which the transforms ``before`` produced.

    Each is (expected bits, function from effort and palette order to FramePlan, always
    finish it, palette orders to try). With ``below``,
    layers are only searched for if something simpler is expected to be smaller.
    """
    h, w = planes[0].shape
    nch = len(planes)
    out = []
    pal = None

    def add(channels, nb_meta, transforms, gain=1.0, always=False):
        def plan(e, order=None):
            if order is None:
                return FramePlan(channels, nb_meta, transforms, dim, e)
            colors, index, _ = _reordered(order, channels[0].a, channels[1].a)
            return FramePlan([colors, EncChannel(index)], nb_meta, transforms, dim, e)
        out.append((plan(1).bits * gain, plan, always, orders if nb_meta else []))

    if palette is not False:
        limit = 1 << 16 if palette else min(MAX_PALETTE, max(16, (w * h) // 8))
        pal = forward_palette(planes, limit)
    orders = _distinct([o for _, o in palette_orders(pal[1].a, pal[2])]) if pal is not None else []
    if pal is not None:
        add([pal[1], EncChannel(pal[2])], 1, before + [pal[0]], always=not before)
    if pal is None or (palette is None and nch > 1 and pal[1].w > SURE_PALETTE):
        direct, transforms = planes, before
        if nc == 3:
            rct = best_rct(planes[:3])
            if rct:
                direct = forward_rct(planes[:3], rct) + planes[3:]
                transforms = before + [rct_transform(rct)]
        add([EncChannel(p) for p in direct], 0, transforms, DIRECT_GAIN)
    can_shape = not jxl and (pal is not None or (nch == 1 and not before)) and max(w, h) < 1 << 15
    if shapes and not can_shape:
        raise ValueError("a shape layer needs a grey or palette image and the .mahi format")
    best = min(c[0] for c in out)
    if below is not None:
        shapes = None if best < below else False
    if can_shape and not shapes and pal is not None and out[0][0] > HOPELESS * best:
        can_shape = False  # shapes work on palette indices, which are far behind here
    if can_shape and shapes is not False:
        found = _shape_candidates(pal, orders, before, planes, dim, force=bool(shapes))
        out = found if shapes else out + found
    return out


def _distinct(orders):
    """Without repeats and without the order the palette already has."""
    seen = {np.arange(len(o)).tobytes() for o in orders[:1]}
    return [o for o in orders if o.tobytes() not in seen and not seen.add(o.tobytes())]


def _reordered(order, colors, index):
    """(palette channel, index plane, new number of each old one)"""
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return EncChannel(colors[:, order], -1, -1), rank[index], rank


def _shape_candidates(pal, orders, before, planes, dim: FrameDimensions, force: bool):
    """Candidates with a layer of stamps and hard shapes. With ``force``, at least one."""
    from .shapefit import CostModel, find_shapes
    from .stampfit import build_stamps, find_glyphs, find_tiles
    meta, index, transforms = ([pal[1]], pal[2], before + [pal[0]]) if pal else ([], planes[0], before)

    def plan(layer, e, order=None):
        head, target = meta, index
        if order is not None:
            colors, target, rank = _reordered(order, pal[1].a, index)
            head, layer = [colors], layer.renumbered(rank.tolist())
        residual = target - np.array(layer.paint(dim.xsize, dim.ysize), dtype=np.int64)
        sheet = [EncChannel(layer.stamps.sheet, -1, -1)] if layer.stamps else []
        return FramePlan(sheet + head + [EncChannel(residual)], len(sheet + head),
                         transforms + [Transform(SHAPES, layer=layer)], dim, e)

    plain = FramePlan(meta + [EncChannel(index)], len(meta), transforms, dim, 1)
    # What one pixel of detail costs, to judge which repeats are worth a stamp.
    detail = np.count_nonzero(CostModel.classes(index, 0)) or 1
    price = plain.bits / detail
    value_bits, coord_bits = max(1, int(index.max()).bit_length()), max(index.shape).bit_length()
    background = int(np.bincount(index.ravel()).argmax())
    colors = pal[1].a if pal else np.arange(1 << value_bits)[None]
    finders = [lambda t, c=c: find_glyphs(t, price, colors, c) for c in GLYPH_CORES]
    finders.append(lambda t: find_tiles(t, price))
    stamps, groups, target, ranked = None, [], index, [(plain.bits, None)]
    while finders:  # each step adds the finder that helps most on what is left
        step = None
        for finder in finders:
            found = finder(target)
            if not found or sum(len(g) for g in groups + found[0]) > MAX_PLACES:
                continue
            layer = ShapeLayer(background, [], value_bits, coord_bits, build_stamps(groups + found[0]))
            bits = plan(layer, 1).bits
            if bits < min(r[0] for r in ranked):
                ranked.append((bits, layer))
                step = (finder, layer.stamps, groups + found[0], found[1])
        if step is None:
            break
        finders.remove(step[0])
        _, stamps, groups, target = step
    for layer in find_shapes(target):
        layer.stamps, layer.value_bits = stamps, value_bits
        ranked.append((plan(layer, 1).bits, layer))
    if force and len(ranked) == 1:
        ranked.append((0, ShapeLayer(0, [], 1, 1)))
    return [(bits, partial(plan, layer), False, orders) for bits, layer in ranked[1:]]


class FramePlan:
    """Transformed channels plus their learned tree and codes.

    ``bits`` is the size of the frame's sections, known without writing them,
    so many alternatives can be compared cheaply. ``wp`` is the parameter set of the
    weighted predictor, ``learning`` replaces entries of ``EFFORT_SETTINGS``.
    """

    def __init__(self, channels: list[EncChannel], nb_meta: int, transforms, dim: FrameDimensions,
                 effort: int, wp: int = 0, **learning):
        self.source = channels, nb_meta, transforms, dim, effort
        self.wp, self.learning = wp, learning
        self.dim = dim
        self.transforms = transforms
        gd = dim.group_dim
        first_big = next((c for c in range(nb_meta, len(channels))
                          if channels[c].w > gd or channels[c].h > gd), len(channels))
        units = [Unit(channels, c, dim.global_stream_id(), (False, c), wp)
                 for c in range(first_big) if channels[c].a.size]
        groups = []  # per group: list of units (empty if nothing to code)
        for g in range(dim.num_groups):
            gx, gy = (g % dim.xsize_groups) * gd, (g // dim.xsize_groups) * gd
            chans = [EncChannel(c.a[gy:gy + gd, gx:gx + gd], c.hshift, c.vshift) for c in channels[first_big:]]
            sid = dim.pass_group_stream_id(g, 0)
            groups.append([Unit(chans, c, sid, (True, c), wp) for c in range(len(chans))])

        head = BitWriter()
        _write_group_header(head, transforms, wp)
        self.bits = float("inf")
        self.header_bits = head.bits_written
        self.streams_of = [units] + groups
        everything = units + [u for us in groups for u in us]
        for tree in learn_trees(everything, effort, **learning):
            before = self.bits
            self._use_tree(tree)
            if before < float("inf") and self.bits > 1.03 * before:
                break  # stronger pruning only gets worse from here
        self.nb_meta = nb_meta
        self.everything = everything
        self.coder = None  # of the tree that copies instead of predicting
        if effort > 1:
            self._use_tree(self.tree, copies=True)
            if nb_meta:  # palette indices: also try copying with hardly any prediction
                self.coder = self._use_tree(copying_trees(everything, self.tree)[0], copies=True)

    def variant(self, **changes) -> "FramePlan":
        """The same channels planned with other settings."""
        return FramePlan(*self.source, **{"wp": self.wp, **self.learning, **changes})

    def uses_wp(self) -> bool:
        """Do the weighted predictor's parameters matter?"""
        return any(n.predictor == WEIGHTED if n.prop < 0 else n.prop == WP_PROPERTY for n in self.tree.flat)

    def refine(self) -> "FramePlan":
        """Learn contexts for the pixels that are not copied, then choose copies again."""
        coder = self.coder
        for _ in range(2):
            if coder is None or coder.covered is None:
                break
            before = self.bits
            trees = copying_trees(self.everything, self.tree, self._literal(coder))
            coder = min((self._use_tree(t, copies=True, runs=coder.runs) for t in trees), key=lambda c: c.bits)
            if self.bits > 0.995 * before:
                break
        return self

    def _literal(self, coder: EntropyEncoder) -> list[np.ndarray]:
        """Per unit, the pixels that no copy of ``coder`` covers."""
        out = []
        for us, (start, length) in zip(self.streams_of, coder.covered):
            sizes = [u.channels[u.ci].a.size for u in us]
            edge = np.zeros(sum(sizes) + 1, dtype=np.int64)
            np.add.at(edge, start, 1)
            np.add.at(edge, start + length, -1)
            out += np.split(np.cumsum(edge[:-1]) == 0, np.cumsum(sizes)[:-1]) if us else []
        return out

    def _use_tree(self, tree, copies: bool = False, runs=None) -> EntropyEncoder:
        """Code everything with ``tree``, optionally with LZ77 copies; keep the result
        if it is the smallest. Returns the coder."""
        tokens = np.array(tree_tokens(tree.flat), dtype=np.int64)
        tree_syms = tokens[:, 0], tokens[:, 1]
        tree_enc = EntropyEncoder(NUM_TREE_CONTEXTS, [tree_syms])

        def stream(us):
            parts = [tree.symbols(u) for u in us] or [(np.zeros(0, np.int64),) * 2]
            return tuple(np.concatenate(p) for p in zip(*parts))

        coder = EntropyEncoder(tree.num_leaves, [stream(us) for us in self.streams_of])
        if copies:
            widest = [max((u.channels[u.ci].w for u in us), default=0) for us in self.streams_of]
            coder = coder.with_copies(widest, runs)
        bits = tree_enc.bits + coder.bits + self.header_bits
        if bits < self.bits:
            self.bits, self.tree, self.tree_syms, self.tree_enc, self.data_enc = bits, tree, tree_syms, tree_enc, coder
        return coder

    def write(self, head: BitWriter) -> bytes:
        """``head`` + TOC + sections."""
        dim = self.dim
        lf = BitWriter()
        lf.write_bool(True)        # LF dequantisation: all default (unused by modular)
        lf.write_bool(True)        # a global MA tree follows
        self.tree_enc.write_header(lf)
        self.tree_enc.write_symbols(lf, *self.tree_syms)
        self.data_enc.write_header(lf)
        _write_group_header(lf, self.transforms, self.wp)
        self.data_enc.write_stream(lf, 0)
        group_writers = []
        for i in range(1, len(self.data_enc.streams)):
            gw = BitWriter()
            if len(self.data_enc.streams[i][0]):
                _write_group_header(gw, [], self.wp)
                self.data_enc.write_stream(gw, i)
            group_writers.append(gw)
        if dim.num_toc_entries() == 1:
            for gw in group_writers:  # (empty: everything fitted in the global stream)
                lf.append(gw)
            sections = [lf.getvalue()]
        else:
            sections = [lf.getvalue()]
            sections += [b""] * dim.num_dc_groups   # LfGroups: nothing at shift >= 3
            sections += [b""]                       # HfGlobal: VarDCT only
            sections += [gw.getvalue() for gw in group_writers]
        write_toc(head, [len(s) for s in sections])
        return head.getvalue() + b"".join(sections)


def _write_group_header(bw: BitWriter, transforms, wp: int = 0) -> None:
    """GroupHeader: use the global tree, weighted predictor parameters, transforms."""
    bw.write_bool(True)
    WeightedHeader(wp).write(bw)
    write_u32(bw, len(transforms), Val(0), Val(1), BitsOffset(4, 2), BitsOffset(8, 18))
    for t in transforms:
        t.write(bw)
