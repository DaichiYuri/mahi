"""Top-level lossless encoder: pixels -> .mahi (or plain .jxl) codestream.

The file it writes is a bare codestream:

    FF 4D                         signature (FF 0A for plain JPEG XL)
    SizeHeader, ImageMetadata     (xyb_encoded = false: samples stored as-is)
    CustomTransformData           (all default)
    FrameHeader                   one modular frame, no loop filters
    TOC                           sizes of the frame's sections
    sections                      LfGlobal | LfGroups | HfGlobal | PassGroups

LfGlobal holds the MA tree, the histograms and the global modular stream:
the transform list (Palette or YCoCg RCT) and every channel that fits in
one 256x256 group. Larger channels are split into 256x256 groups, each a
small modular stream in its own PassGroup section, all sharing the global
tree and histograms.

A .mahi file may add a shape layer (see :mod:`mahi.shapes`) as the last
transform, after the palette. The frame is then encoded without it and with the
layer as it stood after each fitting round, and the smallest result is kept, so
shapes can never make a file bigger.
"""

from __future__ import annotations

from array import array

from .bitstream import BitWriter
from .decoder import JxlImage
from .entropy_encode import EntropyEncoder
from .fields import Val, BitsOffset, write_u32
from .frame_header import FrameHeader, FrameDimensions, write_toc
from .headers import (CODESTREAM_SIGNATURE, MAHI_SIGNATURE, BitDepth, ColorEncoding, ExtraChannelInfo,
                      ImageMetadata, COLORSPACE_GRAY, EC_ALPHA, write_size_header,
                      write_custom_transform_data)
from .modular.encode import Unit, build_tree, encode_unit
from .modular.image import Channel, ModularImage
from .modular.predict import WeightedHeader
from .modular.transforms import SHAPES, Transform, forward_palette, forward_ycocg
from .modular.tree import tree_tokens, NUM_TREE_CONTEXTS
from .shapes import ShapeLayer


def encode(image: JxlImage, effort: int = 2, palette: bool | None = None,
           shapes: bool | None = None, jxl: bool = False) -> bytes:
    """Losslessly encode ``image`` and return the file's bytes.

    ``effort`` 1 is fastest (fixed Gradient predictor), 2 learns a small
    MA tree, and 3 adds the weighted predictor and a deeper tree.
    ``palette`` forces the palette transform on or off (default: on when
    the image has few distinct colours).
    ``shapes`` None keeps the shape layer only if it makes the file smaller,
    False never tries it, and True keeps it even if it is bigger.
    ``jxl`` writes a standard JPEG XL file, which cannot hold shapes.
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
    maxval = (1 << bits) - 1
    for plane in image.planes:
        if len(plane) != h or any(len(r) != w for r in plane):
            raise ValueError("plane size does not match width/height")
        for r in plane:
            for v in r:
                if not 0 <= v <= maxval:
                    raise ValueError(f"sample {v} out of range for {bits}-bit image")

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
    FrameHeader.write_lossless_modular(bw, num_extra=nch - nc, group_size_shift=1)
    fh = FrameHeader(width=w, height=h, group_size_shift=1)
    dim = FrameDimensions(fh)

    # ---- modular image and transforms ------------------------------------------
    full = ModularImage(w, h, bits, 0)
    full.channels = [Channel(w, h, rows=[list(r) for r in plane]) for plane in image.planes]
    transforms = []
    max_colors = min(1024, max(16, (w * h) // 8))
    t = None
    if palette is not False:
        t = forward_palette(full, 0, nch, max_colors if palette is None else 1 << 16)
    if t is None and nc == 3:
        t = forward_ycocg(full, 0)
    if t is not None:
        transforms.append(t)

    use_shapes = shapes is not False and not jxl and len(full.channels) == full.nb_meta_channels + 1
    if not use_shapes:
        if shapes:
            raise ValueError("a shape layer needs a grey or palette image and the .mahi format")
        return _encode_frame(bw, full, transforms, dim, effort)
    plain = None if shapes else _encode_frame(bw, full, transforms, dim, effort)
    from .shapefit import find_shapes  # numpy and scikit-image: only needed here
    channel = full.channels[-1]
    rows = channel.rows
    best = plain
    layers = find_shapes(rows)
    if shapes and not layers:
        layers = [ShapeLayer(0, [], 1, 1)]
    for layer in layers:
        channel.rows = [r[:] for r in rows]
        layer.add_to(channel.rows, -1)
        data = _encode_frame(bw, full, transforms + [Transform(SHAPES, layer=layer)], dim, effort)
        if best is None or len(data) < len(best):
            best = data
    return best


def _encode_frame(head: BitWriter, full: ModularImage, transforms, dim: FrameDimensions,
                  effort: int) -> bytes:
    """Code the transformed channels; returns ``head`` + TOC + sections."""
    bw = BitWriter()
    bw.append(head)

    # ---- split channels into streams --------------------------------------
    gd = dim.group_dim
    first_big = len(full.channels)
    for c in range(full.nb_meta_channels, len(full.channels)):
        if full.channels[c].w > gd or full.channels[c].h > gd:
            first_big = c
            break
    units = [Unit(full.channels, c, dim.global_stream_id(), (False, c))
             for c in range(first_big) if full.channels[c].w and full.channels[c].h]
    groups = []  # per group: list of units (empty if nothing to code)
    for g in range(dim.num_groups):
        gx, gy = (g % dim.xsize_groups) * gd, (g // dim.xsize_groups) * gd
        chans = []
        for fc in full.channels[first_big:]:
            cw, chh = min(gd, fc.w - gx), min(gd, fc.h - gy)
            chans.append(Channel(cw, chh, fc.hshift, fc.vshift,
                                 [fc.rows[gy + y][gx:gx + cw] for y in range(chh)]))
        sid = dim.pass_group_stream_id(g, 0)
        groups.append([Unit(chans, c, sid, (True, c)) for c in range(len(chans))])

    # ---- MA tree and residual symbols ---------------------------------------
    wp_header = WeightedHeader()
    tree = build_tree(units + [u for us in groups for u in us], effort, wp_header)
    num_leaves = sum(1 for n in tree if n.prop < 0)
    tree_syms = tree_tokens(tree)
    tree_enc = EntropyEncoder(NUM_TREE_CONTEXTS)
    tree_enc.add_all(tree_syms)

    def stream_symbols(us):
        ctxs, vals = array("H"), array("Q")
        for u in us:
            encode_unit(u, tree, wp_header, ctxs, vals)
        return ctxs, vals

    global_syms = stream_symbols(units)
    group_syms = [stream_symbols(us) for us in groups]
    data_enc = EntropyEncoder(num_leaves, num_streams=bool(units) + sum(1 for us in groups if us))
    for ctxs, vals in [global_syms] + group_syms:
        data_enc.add_all(zip(ctxs, vals))

    # ---- sections -----------------------------------------------------------
    lf = BitWriter()
    lf.write_bool(True)        # LF dequantisation: all default (unused by modular)
    lf.write_bool(True)        # a global MA tree follows
    tree_enc.write_header(lf)
    tree_enc.write_symbols(lf, tree_syms)
    data_enc.write_header(lf)
    _write_group_header(lf, transforms)
    data_enc.write_symbols(lf, zip(*global_syms))

    group_writers = []
    for us, (ctxs, vals) in zip(groups, group_syms):
        gw = BitWriter()
        if us:
            _write_group_header(gw, [])
            data_enc.write_symbols(gw, zip(ctxs, vals))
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
    write_toc(bw, [len(s) for s in sections])
    out = bytearray(bw.getvalue())
    for s in sections:
        out += s
    return bytes(out)


def _write_group_header(bw: BitWriter, transforms) -> None:
    """GroupHeader: use the global tree, default WP params, transforms."""
    bw.write_bool(True)
    WeightedHeader.write_default(bw)
    write_u32(bw, len(transforms), Val(0), Val(1), BitsOffset(4, 2), BitsOffset(8, 18))
    for t in transforms:
        t.write(bw)
