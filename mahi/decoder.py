"""Top-level decoder: codestream -> pixels (lib/jxl/decode.cc, dec_frame.cc,
dec_modular.cc).

Supported: modular (lossless) frames of any size, with RCT, Palette and
Squeeze, ANS or prefix codes, LZ77, global or local MA trees, alpha and
other extra channels, ICC profiles (skipped), containers, and animations
whose frames all cover the whole image with 'replace' blending.

Not supported (a :class:`JxlError` names the feature): VarDCT (lossy)
frames, XYB, YCbCr, patches, splines, noise, upsampling, cropped frames,
non-trivial blending, and loop filters on modular frames.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from .bitstream import BitReader, JxlError
from .container import extract_codestream
from .headers import (CODESTREAM_SIGNATURE, MAHI_SIGNATURE, MIXED_SIGNATURE, ImageMetadata, read_size_header,
                      read_custom_transform_data, skip_icc_stream)
from .frame_header import (FrameHeader, FrameDimensions, read_toc, ENCODING_MODULAR,
                           FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE, FRAME_DC, COLOR_TRANSFORM_NONE,
                           BLEND_REPLACE, FLAG_PATCHES, FLAG_SPLINES, FLAG_NOISE)
from .compose import PatchDictionary, ReferenceFrame, blend_frame_onto_canvas
from .entropy import decode_histograms
from .modular.image import Channel, ModularImage
from .modular.decode import GlobalTree, modular_decode
from .modular.transforms import SHAPES
from .modular.tree import decode_tree
from .shapes import ShapeLayer
from .smooth import SmoothLayer


@dataclass
class JxlImage:
    """Decoded (or to-be-encoded) image.

    ``planes`` holds one list of rows per channel, colour channels first
    (1 for grey, 3 for RGB), then extra channels such as alpha.
    """

    width: int
    height: int
    planes: list[list[list[int]]]
    bits_per_sample: int = 8
    num_color_channels: int = 3
    has_alpha: bool = False
    float_samples: bool = False
    icc_encoded: bytes | None = None
    frames: list["JxlImage"] = field(default_factory=list)
    shape_layer: ShapeLayer | None = None    # these two are set by decode()
    smooth_layer: SmoothLayer | None = None
    extra_channel_types: list[int] = field(default_factory=list)  # 0 = alpha, 2 = spot, 4 = black

    def alpha_plane(self):
        """The first alpha channel's plane, or None."""
        types = self.extra_channel_types or ([0] if self.has_alpha else [])
        if 0 not in types:
            return None
        return self.planes[self.num_color_channels + types.index(0)]

    @property
    def num_channels(self) -> int:
        return len(self.planes)

    def pixel(self, x: int, y: int) -> tuple:
        return tuple(p[y][x] for p in self.planes)


def decode(data: bytes, apply_orientation: bool = True) -> JxlImage:
    """Decode a .jxl file (bare codestream or container) into a :class:`JxlImage`.

    For animations the first frame is returned, and all frames are in
    ``image.frames``. Like libjxl, the EXIF-style orientation stored in the
    header is applied unless ``apply_orientation`` is False.
    """
    if data[:2] == b"\xff\x4a":
        from .libjxl import decode_jpeg_pixels
        return decode_jpeg_pixels(data)
    if data[:2] == MIXED_SIGNATURE:
        from .mixing import read_mixed
        return read_mixed(data)
    cs = extract_codestream(data)
    is_mahi = cs[:2] == MAHI_SIGNATURE
    if not is_mahi and cs[:2] != CODESTREAM_SIGNATURE:
        raise JxlError("missing codestream signature")
    br = BitReader(cs, 2)

    # ---- image headers ------------------------------------------------
    xsize, ysize = read_size_header(br)
    meta = ImageMetadata.read(br)
    read_custom_transform_data(br, meta.xyb_encoded)
    icc = skip_icc_stream(br) if meta.color_encoding.want_icc else None
    if meta.have_preview:
        raise JxlError("preview frames are not supported")
    br.jump_to_byte_boundary()
    br.check_bounds("image header")
    if meta.xyb_encoded:
        raise JxlError("XYB-encoded (lossy) images are not supported; only lossless modular")

    # ---- frames -------------------------------------------------------
    nc = 1 if meta.color_encoding.is_gray else 3
    has_alpha = any(ec.type == 0 for ec in meta.extra_channels)
    frames = []
    shape_layer = smooth_layer = None
    refs: list[ReferenceFrame | None] = [None] * 4  # the four reference slots
    pos = br.byte_position()
    while True:
        fbr = BitReader(cs, pos)
        fh = FrameHeader.read(fbr, meta, xsize, ysize)
        planes, patches, end, layers = _decode_frame(cs, fbr, fh, meta, refs, is_mahi)
        for layer in layers:
            if isinstance(layer, SmoothLayer):
                smooth_layer = layer
            else:
                shape_layer = layer
        pos = end
        is_shown = fh.frame_type in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE)
        visible = is_shown and (fh.is_last or fh.duration > 0)
        referenced = _can_be_referenced(fh)
        blending = _needs_blending(fh)
        if not (patches or blending or referenced):
            # Common case: one full frame that replaces the canvas.
            if visible:
                frames.append(_int_output(planes, meta, nc))
        else:
            fpl = _to_float(planes, meta, nc)
            if patches:
                patches.apply(fpl, refs, meta.extra_channels)
            if referenced and fh.save_before_color_transform:
                refs[fh.save_as_reference] = ReferenceFrame(fpl, fh.width, fh.height,
                                                            fh.x0, fh.y0, True)
            canvas = fpl
            if blending:
                canvas = blend_frame_onto_canvas(fpl, fh.width, fh.height, fh.x0, fh.y0,
                                                 xsize, ysize, refs, fh.blending,
                                                 fh.ec_blending, meta.extra_channels)
            if referenced and not fh.save_before_color_transform:
                if is_shown:
                    refs[fh.save_as_reference] = ReferenceFrame(canvas, xsize, ysize)
                else:
                    refs[fh.save_as_reference] = ReferenceFrame(fpl, fh.width, fh.height,
                                                                fh.x0, fh.y0, False)
            if visible:
                frames.append(_float_output(canvas, meta, nc))
        if fh.is_last:
            break
        if pos >= len(cs):
            raise JxlError("codestream ended before the last frame")

    if apply_orientation and meta.orientation != 1:
        frames = [[orient_plane(p, meta.orientation) for p in f] for f in frames]
        if meta.orientation >= 5:
            xsize, ysize = ysize, xsize
    ec_types = [ec.type for ec in meta.extra_channels]
    images = [JxlImage(xsize, ysize, p, meta.bit_depth.bits_per_sample, nc, has_alpha,
                       meta.bit_depth.floating_point, icc, extra_channel_types=ec_types)
              for p in frames]
    first = images[0]
    first.frames = images
    first.shape_layer, first.smooth_layer = shape_layer, smooth_layer
    return first


def orient_plane(rows, orientation: int):
    """Apply one of the 8 EXIF orientations to a plane (rows of samples)."""
    h, w = len(rows), len(rows[0]) if rows else 0
    if orientation == 1:
        return rows
    if orientation == 2:   # mirror horizontally
        return [r[::-1] for r in rows]
    if orientation == 3:   # rotate 180
        return [r[::-1] for r in rows[::-1]]
    if orientation == 4:   # mirror vertically
        return rows[::-1]
    if orientation == 5:   # transpose
        return [[rows[c][r] for c in range(h)] for r in range(w)]
    if orientation == 6:   # rotate 90 clockwise
        return [[rows[h - 1 - c][r] for c in range(h)] for r in range(w)]
    if orientation == 7:   # anti-transpose
        return [[rows[h - 1 - c][w - 1 - r] for c in range(h)] for r in range(w)]
    if orientation == 8:   # rotate 90 counter-clockwise
        return [[rows[c][w - 1 - r] for c in range(h)] for r in range(w)]
    raise JxlError(f"invalid orientation {orientation}")


def _can_be_referenced(fh: FrameHeader) -> bool:
    """Frames that are not last are kept in slot ``save_as_reference``."""
    return (not fh.is_last and fh.frame_type != FRAME_DC
            and (fh.duration == 0 or fh.save_as_reference != 0))


def _needs_blending(fh: FrameHeader) -> bool:
    """A frame must be composited unless it covers the canvas and replaces it."""
    if fh.frame_type not in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE):
        return False
    replace_all = fh.blending.mode == BLEND_REPLACE and all(
        b.mode == BLEND_REPLACE for b in fh.ec_blending)
    return fh.custom_size_or_origin or not replace_all


def _decode_frame(cs: bytes, br: BitReader, fh: FrameHeader, meta: ImageMetadata, refs,
                  is_mahi: bool = False):
    """Decode one frame's samples.

    Returns ``(planes, patches, end, layers)``: the integer planes as decoded
    (colour then extra channels, frame-sized), the frame's
    :class:`PatchDictionary` or None, and the byte offset after the frame.
    """
    if fh.encoding != ENCODING_MODULAR:
        raise JxlError("VarDCT (lossy) frames are not supported; only lossless modular")
    if fh.color_transform != COLOR_TRANSFORM_NONE:
        raise JxlError("YCbCr/XYB frames are not supported")
    if fh.flags & (FLAG_SPLINES | FLAG_NOISE):
        raise JxlError("splines and noise are not supported")
    if fh.loop_filter.gab or fh.loop_filter.epf_iters:
        raise JxlError("loop filters on modular frames are not supported")
    if any(u != 1 for u in fh.ec_upsampling):
        raise JxlError("extra-channel upsampling is not supported")

    dim = FrameDimensions(fh)
    num_entries = dim.num_toc_entries()
    sizes, permutation = read_toc(br, num_entries)
    br.check_bounds("TOC")
    base = br.byte_position()
    offsets = []
    acc = 0
    for s in sizes:
        offsets.append(acc)
        acc += s
    end = base + acc
    if end > len(cs):
        raise JxlError("frame sections extend past the end of the codestream")
    if permutation is not None:
        # Logical section i is stored at bitstream position permutation[i].
        offsets = [offsets[permutation[i]] for i in range(num_entries)]
        sizes = [sizes[permutation[i]] for i in range(num_entries)]

    def section(i: int) -> BitReader:
        return BitReader(cs, base + offsets[i], base + offsets[i] + sizes[i])

    single = num_entries == 1
    shared = section(0) if single else None

    # ---- LfGlobal ---------------------------------------------------------
    r = shared or section(0)
    nb_extra = len(meta.extra_channels)
    patches = None
    if fh.flags & FLAG_PATCHES:
        patches = PatchDictionary.read(r, dim.xsize, dim.ysize, nb_extra, refs)
    if not r.read_bool():  # DequantDC all_default; only used by VarDCT
        for _ in range(3):
            r.read(16)
    nb_color = 1 if meta.color_encoding.is_gray else 3
    full = ModularImage(dim.xsize, dim.ysize, meta.bit_depth.bits_per_sample, nb_color + nb_extra)
    gtree = None
    if r.read_bool():  # has global tree
        limit = min(1 << 22, 1024 + dim.xsize * dim.ysize * (nb_color + nb_extra) // 16)
        tree = decode_tree(r, limit)
        code = decode_histograms(r, (len(tree) + 1) // 2)
        gtree = GlobalTree(tree, code)
    global_header = modular_decode(r, full, dim.global_stream_id(), gtree,
                                   max_chan_size=dim.group_dim)

    # Channels not yet decoded (too big for the global stream) go per group.
    first_group_ch = len(full.channels)
    for c in range(full.nb_meta_channels, len(full.channels)):
        ch = full.channels[c]
        if ch.w > dim.group_dim or ch.h > dim.group_dim:
            first_group_ch = c
            break

    # ---- LfGroups (channels with shift >= 3, i.e. from Squeeze) -------------
    for g in range(dim.num_dc_groups):
        r = shared or section(1 + g)
        gx, gy = g % dim.xsize_dc_groups, g // dim.xsize_dc_groups
        _decode_group(r, full, first_group_ch, gx * dim.dc_group_dim, gy * dim.dc_group_dim,
                      dim.dc_group_dim, 3, 1000, dim.lf_group_stream_id(g), gtree)

    # ---- HfGlobal: nothing for modular frames ------------------------------
    # ---- PassGroups ---------------------------------------------------------
    for p in range(dim.num_passes):
        min_shift, max_shift = fh.passes.downsampling_bracket(p)
        for g in range(dim.num_groups):
            r = shared or section(2 + dim.num_dc_groups + p * dim.num_groups + g)
            gx, gy = g % dim.xsize_groups, g // dim.xsize_groups
            _decode_group(r, full, first_group_ch, gx * dim.group_dim, gy * dim.group_dim,
                          dim.group_dim, min_shift, max_shift,
                          dim.pass_group_stream_id(g, p), gtree)

    layers = [t.layer for t in global_header.transforms if t.id == SHAPES]
    if layers and not is_mahi:
        raise JxlError("invalid transform id")

    # ---- undo global transforms and convert ---------------------------------
    full.undo_transforms(global_header.wp_header)
    if len(full.channels) != nb_color + nb_extra:
        raise JxlError("channel count mismatch after undoing transforms")
    return [ch.rows for ch in full.channels], patches, end, layers


def _decode_group(br, full: ModularImage, first_ch: int, x0: int, y0: int, size: int,
                  min_shift: int, max_shift: int, stream_id: int, gtree) -> None:
    """Decode the part of each remaining channel that falls in one group
    (ModularFrameDecoder::DecodeGroup), then copy it into the full image."""
    sub = ModularImage(size, size, full.bitdepth, 0)
    targets = []
    for c in range(first_ch, len(full.channels)):
        fc = full.channels[c]
        shift = min(fc.hshift, fc.vshift)
        if shift > max_shift or shift < min_shift:
            continue
        cx0, cy0 = x0 >> fc.hshift, y0 >> fc.vshift
        cw = max(0, min(size >> fc.hshift, fc.w - cx0))
        ch_ = max(0, min(size >> fc.vshift, fc.h - cy0))
        if cw == 0 or ch_ == 0:
            continue
        sub.channels.append(Channel(cw, ch_, fc.hshift, fc.vshift))
        targets.append((fc, cx0, cy0))
    if not sub.channels:
        return
    header = modular_decode(br, sub, stream_id, gtree)
    sub.undo_transforms(header.wp_header)
    if len(sub.channels) != len(targets):
        raise JxlError("group transforms changed the channel count")
    for gc, (fc, cx0, cy0) in zip(sub.channels, targets):
        for y in range(gc.h):
            fc.rows[cy0 + y][cx0:cx0 + gc.w] = gc.rows[y]


def _bit_depths(meta: ImageMetadata, nc: int):
    return [meta.bit_depth] * nc + [ec.bit_depth for ec in meta.extra_channels]


def _int_output(planes, meta: ImageMetadata, nc: int):
    """Decoded integers -> output samples, without any float round trip."""
    return [_convert_plane(p, bd) for p, bd in zip(planes, _bit_depths(meta, nc))]


def _convert_plane(rows, bd) -> list[list]:
    """Integer images are clamped to [0, 2**bits - 1]. Float images store the
    raw IEEE bit pattern in the integers, so we reinterpret it."""
    if bd.floating_point:
        if bd.bits_per_sample == 32:
            return [[struct.unpack("<f", (v & 0xFFFFFFFF).to_bytes(4, "little"))[0] for v in row]
                    for row in rows]
        if bd.bits_per_sample == 16 and bd.exponent_bits == 5:
            return [[struct.unpack("<e", (v & 0xFFFF).to_bytes(2, "little"))[0] for v in row]
                    for row in rows]
        raise JxlError("unsupported floating-point sample format")
    maxval = (1 << bd.bits_per_sample) - 1
    return [[0 if v < 0 else (maxval if v > maxval else v) for v in row] for row in rows]


def _to_float(planes, meta: ImageMetadata, nc: int):
    """Integers -> nominal [0, 1] floats, with 3 colour planes (grey copied),
    as libjxl's render pipeline uses for patches and blending."""
    out = []
    for rows, bd in zip(planes, _bit_depths(meta, nc)):
        if bd.floating_point:
            out.append(_convert_plane(rows, bd))
        else:
            scale = 1.0 / ((1 << bd.bits_per_sample) - 1)
            out.append([[v * scale for v in row] for row in rows])
    if nc == 1:
        out[1:1] = [[r[:] for r in out[0]], [r[:] for r in out[0]]]
    return out


def _float_output(planes, meta: ImageMetadata, nc: int):
    """Composited floats -> output samples (rounded integers for int images)."""
    if nc == 1:
        planes = [planes[0]] + planes[3:]
    out = []
    for rows, bd in zip(planes, _bit_depths(meta, nc)):
        if bd.floating_point:
            out.append([list(r) for r in rows])
            continue
        m = (1 << bd.bits_per_sample) - 1
        out.append([[0 if v <= 0 else (m if v >= 1 else int(v * m + 0.5)) for v in r] for r in rows])
    return out
