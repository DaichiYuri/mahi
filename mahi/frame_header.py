"""Frame header, loop filter, TOC and frame geometry.

Ports lib/jxl/frame_header.cc, loop_filter.cc, toc.cc and
frame_dimensions.h.

A frame is split into *sections*, each independently decodable:

* LfGlobal  - global data, including the global MA tree and histograms
* LfGroup   - one per 2048x2048 "DC group" (low-resolution data)
* HfGlobal  - VarDCT-only global data (empty for modular frames)
* PassGroup - one per 256x256 group per progressive pass

The TOC lists each section's size in bytes. When the frame has only one
group and one pass, all sections share a single TOC entry and follow each
other without byte alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bitstream import BitReader, BitWriter, JxlError
from .fields import (Val, Bits, BitsOffset, read_u32, write_u32, read_u64, write_u64,
                     read_f16, read_extensions, write_no_extensions, read_name, write_name,
                     unpack_signed)
from .headers import ImageMetadata

FRAME_REGULAR, FRAME_DC, FRAME_REFERENCE_ONLY, FRAME_SKIP_PROGRESSIVE = 0, 1, 2, 3
ENCODING_VARDCT, ENCODING_MODULAR = 0, 1
BLEND_REPLACE, BLEND_ADD, BLEND_BLEND, BLEND_MULADD, BLEND_MUL = 0, 1, 2, 3, 4
FLAG_NOISE, FLAG_PATCHES, FLAG_SPLINES, FLAG_USE_DC_FRAME = 1, 2, 16, 32
COLOR_TRANSFORM_XYB, COLOR_TRANSFORM_NONE, COLOR_TRANSFORM_YCBCR = 0, 1, 2

_TOC_DIST = (Bits(10), BitsOffset(14, 1024), BitsOffset(22, 17408), BitsOffset(30, 4211712))
NUM_QUANT_TABLES = 17


@dataclass
class BlendingInfo:
    mode: int = BLEND_REPLACE
    alpha_channel: int = 0
    clamp: bool = False
    source: int = 0

    @staticmethod
    def read(br: BitReader, num_extra: int, is_partial: bool) -> "BlendingInfo":
        b = BlendingInfo()
        b.mode = read_u32(br, Val(0), Val(1), Val(2), BitsOffset(2, 3))
        uses_alpha = num_extra > 0 and b.mode in (BLEND_BLEND, BLEND_MULADD)
        if uses_alpha:
            b.alpha_channel = read_u32(br, Val(0), Val(1), Val(2), BitsOffset(3, 3))
        if uses_alpha or b.mode == BLEND_MUL:
            b.clamp = br.read_bool()
        if b.mode != BLEND_REPLACE or is_partial:
            b.source = read_u32(br, Val(0), Val(1), Val(2), Val(3))
        return b


@dataclass
class Passes:
    num_passes: int = 1
    num_downsample: int = 0
    shift: list[int] = field(default_factory=lambda: [0])
    downsample: list[int] = field(default_factory=list)
    last_pass: list[int] = field(default_factory=list)

    @staticmethod
    def read(br: BitReader) -> "Passes":
        p = Passes()
        p.num_passes = read_u32(br, Val(1), Val(2), Val(3), BitsOffset(3, 4))
        if p.num_passes != 1:
            p.num_downsample = read_u32(br, Val(0), Val(1), Val(2), BitsOffset(1, 3))
            p.shift = [br.read(2) for _ in range(p.num_passes - 1)] + [0]
            p.downsample = [read_u32(br, Val(1), Val(2), Val(4), Val(8)) for _ in range(p.num_downsample)]
            p.last_pass = [read_u32(br, Val(0), Val(1), Val(2), Bits(3)) for _ in range(p.num_downsample)]
        return p

    def downsampling_bracket(self, pass_index: int) -> tuple[int, int]:
        """Range of channel shifts decoded in a pass (GetDownsamplingBracket)."""
        max_shift, min_shift = 2, 3
        i = 0
        while True:
            for j in range(self.num_downsample):
                if i == self.last_pass[j]:
                    min_shift = {8: 3, 4: 2, 2: 1, 1: 0}[self.downsample[j]]
            if i == self.num_passes - 1:
                min_shift = 0
            if i == pass_index:
                return min_shift, max_shift
            max_shift = min_shift - 1
            i += 1


@dataclass
class LoopFilter:
    gab: bool = True
    epf_iters: int = 1

    @staticmethod
    def read(br: BitReader, is_modular: bool) -> "LoopFilter":
        lf = LoopFilter()
        if br.read_bool():  # all_default: gaborish on, 1 EPF iteration
            return lf
        lf.gab = br.read_bool()
        if lf.gab and br.read_bool():  # gab_custom
            for _ in range(6):
                read_f16(br)
        lf.epf_iters = br.read(2)
        if lf.epf_iters > 0:
            if not is_modular and br.read_bool():  # epf_sharp_custom
                for _ in range(8):
                    read_f16(br)
            if br.read_bool():  # epf_weight_custom
                for _ in range(5):
                    read_f16(br)
            if br.read_bool():  # epf_sigma_custom
                if not is_modular:
                    read_f16(br)
                for _ in range(3):
                    read_f16(br)
            if is_modular:
                read_f16(br)  # epf_sigma_for_modular
        read_extensions(br)
        return lf

    @staticmethod
    def write_disabled(bw: BitWriter) -> None:
        bw.write_bool(False)  # all_default
        bw.write_bool(False)  # gab
        bw.write(2, 0)        # epf_iters
        write_no_extensions(bw)


@dataclass
class FrameHeader:
    frame_type: int = FRAME_REGULAR
    encoding: int = ENCODING_VARDCT
    flags: int = 0
    color_transform: int = COLOR_TRANSFORM_XYB
    chroma_subsampling: list[int] = field(default_factory=lambda: [0, 0, 0])
    upsampling: int = 1
    ec_upsampling: list[int] = field(default_factory=list)
    group_size_shift: int = 1
    passes: Passes = field(default_factory=Passes)
    dc_level: int = 0
    custom_size_or_origin: bool = False
    x0: int = 0
    y0: int = 0
    width: int = 0
    height: int = 0
    blending: BlendingInfo = field(default_factory=BlendingInfo)
    ec_blending: list[BlendingInfo] = field(default_factory=list)
    duration: int = 0
    is_last: bool = True
    save_as_reference: int = 0
    save_before_color_transform: bool = False
    name: str = ""
    loop_filter: LoopFilter = field(default_factory=LoopFilter)

    @staticmethod
    def read(br: BitReader, meta: ImageMetadata, image_w: int, image_h: int) -> "FrameHeader":
        fh = FrameHeader()
        num_ec = len(meta.extra_channels)
        fh.width, fh.height = image_w, image_h
        fh.ec_upsampling = [1] * num_ec
        if br.read_bool():  # all_default: a full-size VarDCT frame
            fh.color_transform = COLOR_TRANSFORM_XYB if meta.xyb_encoded else COLOR_TRANSFORM_NONE
            fh.loop_filter = LoopFilter()
            fh.blending = BlendingInfo()
            fh.ec_blending = [BlendingInfo() for _ in range(num_ec)]
            return fh
        fh.frame_type = read_u32(br, Val(0), Val(1), Val(2), Val(3))
        fh.encoding = ENCODING_MODULAR if br.read_bool() else ENCODING_VARDCT
        fh.flags = read_u64(br)
        if meta.xyb_encoded:
            fh.color_transform = COLOR_TRANSFORM_XYB
        else:
            fh.color_transform = COLOR_TRANSFORM_YCBCR if br.read_bool() else COLOR_TRANSFORM_NONE
        if fh.color_transform == COLOR_TRANSFORM_YCBCR and not fh.flags & FLAG_USE_DC_FRAME:
            fh.chroma_subsampling = [br.read(2) for _ in range(3)]
        if not fh.flags & FLAG_USE_DC_FRAME:
            fh.upsampling = read_u32(br, Val(1), Val(2), Val(4), Val(8))
            for i, ec in enumerate(meta.extra_channels):
                u = read_u32(br, Val(1), Val(2), Val(4), Val(8))
                fh.ec_upsampling[i] = u << ec.dim_shift
        if fh.encoding == ENCODING_MODULAR:
            fh.group_size_shift = br.read(2)
        if fh.encoding == ENCODING_VARDCT and fh.color_transform == COLOR_TRANSFORM_XYB:
            br.read(3)  # x_qm_scale
            br.read(3)  # b_qm_scale
        if fh.frame_type != FRAME_REFERENCE_ONLY:
            fh.passes = Passes.read(br)
        if fh.frame_type == FRAME_DC:
            fh.dc_level = read_u32(br, Val(1), Val(2), Val(3), Val(4))
        is_partial = False
        if fh.frame_type != FRAME_DC:
            fh.custom_size_or_origin = br.read_bool()
            if fh.custom_size_or_origin:
                d = (Bits(8), BitsOffset(11, 256), BitsOffset(14, 2304), BitsOffset(30, 18688))
                if fh.frame_type in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE):
                    fh.x0 = unpack_signed(read_u32(br, *d))
                    fh.y0 = unpack_signed(read_u32(br, *d))
                fh.width = read_u32(br, *d)
                fh.height = read_u32(br, *d)
                if fh.frame_type in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE):
                    is_partial = (fh.x0 > 0 or fh.y0 > 0 or fh.width + fh.x0 < image_w
                                  or fh.height + fh.y0 < image_h)
        if fh.frame_type in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE):
            fh.blending = BlendingInfo.read(br, num_ec, is_partial)
            fh.ec_blending = [BlendingInfo.read(br, num_ec, is_partial) for _ in range(num_ec)]
            if meta.have_animation:
                fh.duration = read_u32(br, Val(0), Val(1), Bits(8), Bits(32))
                if meta.animation.have_timecodes:
                    br.read(32)
            fh.is_last = br.read_bool()
        else:
            fh.is_last = False
        if fh.frame_type != FRAME_DC and not fh.is_last:
            fh.save_as_reference = read_u32(br, Val(0), Val(1), Val(2), Val(3))
        if fh.frame_type != FRAME_DC:
            can_be_referenced = not fh.is_last and (fh.duration == 0 or fh.save_as_reference != 0)
            if (can_be_referenced and fh.blending.mode == BLEND_REPLACE and not is_partial
                    and fh.frame_type in (FRAME_REGULAR, FRAME_SKIP_PROGRESSIVE)):
                fh.save_before_color_transform = br.read_bool()
            elif fh.frame_type == FRAME_REFERENCE_ONLY:
                fh.save_before_color_transform = br.read_bool()
        else:
            fh.save_before_color_transform = True
        fh.name = read_name(br)
        fh.loop_filter = LoopFilter.read(br, fh.encoding == ENCODING_MODULAR)
        read_extensions(br)
        return fh

    @staticmethod
    def write_lossless_modular(bw: BitWriter, num_extra: int, group_size_shift: int = 1) -> None:
        """Write the header of a single, full-size, lossless modular frame."""
        bw.write_bool(False)                   # all_default
        write_u32(bw, FRAME_REGULAR, Val(0), Val(1), Val(2), Val(3))
        bw.write_bool(True)                    # is_modular
        write_u64(bw, 0)                       # flags
        bw.write_bool(False)                   # YCbCr? (only because xyb_encoded=False)
        write_u32(bw, 1, Val(1), Val(2), Val(4), Val(8))       # upsampling
        for _ in range(num_extra):
            write_u32(bw, 1, Val(1), Val(2), Val(4), Val(8))   # ec upsampling
        bw.write(2, group_size_shift)
        write_u32(bw, 1, Val(1), Val(2), Val(3), BitsOffset(3, 4))  # num_passes
        bw.write_bool(False)                   # custom_size_or_origin
        for _ in range(1 + num_extra):         # blending info (color + each EC)
            write_u32(bw, BLEND_REPLACE, Val(0), Val(1), Val(2), BitsOffset(2, 3))
        bw.write_bool(True)                    # is_last
        write_name(bw, "")
        LoopFilter.write_disabled(bw)
        write_no_extensions(bw)


class FrameDimensions:
    """Group layout of a frame (FrameDimensions in frame_dimensions.h)."""

    def __init__(self, fh: FrameHeader):
        if fh.upsampling != 1:
            raise JxlError("frame upsampling is not supported")
        self.xsize = fh.width
        self.ysize = fh.height
        self.group_dim = 128 << fh.group_size_shift
        self.dc_group_dim = self.group_dim * 8
        self.xsize_groups = -(-self.xsize // self.group_dim)
        self.ysize_groups = -(-self.ysize // self.group_dim)
        self.xsize_dc_groups = -(-self.xsize // self.dc_group_dim)
        self.ysize_dc_groups = -(-self.ysize // self.dc_group_dim)
        self.num_groups = self.xsize_groups * self.ysize_groups
        self.num_dc_groups = self.xsize_dc_groups * self.ysize_dc_groups
        self.num_passes = fh.passes.num_passes

    def num_toc_entries(self) -> int:
        if self.num_groups == 1 and self.num_passes == 1:
            return 1
        return 1 + self.num_dc_groups + 1 + self.num_groups * self.num_passes

    # Stream ids (ModularStreamId::ID): property 1 of the MA tree.
    def global_stream_id(self) -> int:
        return 0

    def lf_group_stream_id(self, dc_group: int) -> int:
        return 1 + self.num_dc_groups + dc_group

    def pass_group_stream_id(self, group: int, pass_index: int = 0) -> int:
        return 1 + 3 * self.num_dc_groups + NUM_QUANT_TABLES + self.num_groups * pass_index + group


def read_toc(br: BitReader, num_entries: int) -> tuple[list[int], list[int] | None]:
    """Read the TOC: an optional section permutation, then section sizes."""
    from .entropy import decode_histograms, SymbolReader
    permutation = None
    if br.read_bool():
        # Permutation coded as a Lehmer code with 8 contexts (DecodePermutation).
        code = decode_histograms(br, 8)
        reader = SymbolReader(code, br)

        def ctx(v):
            return min(7, v.bit_length())  # HybridUintConfig(0,0,0) token, capped

        end = reader.read(ctx(num_entries))
        if end > num_entries:
            raise JxlError("invalid TOC permutation")
        lehmer = [0] * num_entries
        last = 0
        for i in range(end):
            lehmer[i] = reader.read(ctx(last))
            last = lehmer[i]
            if lehmer[i] >= num_entries - i:
                raise JxlError("invalid Lehmer code")
        if not reader.check_final_state():
            raise JxlError("invalid TOC permutation stream")
        remaining = list(range(num_entries))
        permutation = [remaining.pop(code) for code in lehmer]
    br.jump_to_byte_boundary()
    sizes = [read_u32(br, *_TOC_DIST) for _ in range(num_entries)]
    br.jump_to_byte_boundary()
    return sizes, permutation


def write_toc(bw: BitWriter, sizes: list[int]) -> None:
    bw.write_bool(False)  # no permutation
    bw.zero_pad_to_byte()
    for s in sizes:
        write_u32(bw, s, *_TOC_DIST)
    bw.zero_pad_to_byte()
