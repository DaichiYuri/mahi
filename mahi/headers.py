"""Codestream headers: SizeHeader, ImageMetadata, ColorEncoding, ...

Ports the ``VisitFields`` methods of lib/jxl/headers.cc, image_metadata.cc
and color_encoding_internal.cc. In libjxl one visitor function serves both
reading and writing; here each header has an explicit ``read`` and
``write`` so the bit layout is easy to follow.

Many bundles start with an ``all_default`` bit: if it is 1, every field
takes its default value and nothing else is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bitstream import BitReader, BitWriter, JxlError
from .fields import (Val, Bits, BitsOffset, read_u32, write_u32, read_u64, read_f16,
                     read_enum, write_enum, read_extensions, write_no_extensions,
                     read_name, write_name, unpack_signed)

CODESTREAM_SIGNATURE = b"\xff\x0a"
MIXED_SIGNATURE = b"\xff\x4e"  # .mahi: coded by context mixing (mixing.py, photo.py)
MAHI_SIGNATURE = b"\xff\x4d"  # .mahi: a JPEG XL codestream that may hold a shape layer

# Fixed aspect ratios usable by SizeHeader.ratio (1..7).
_ASPECT_RATIOS = {1: (1, 1), 2: (12, 10), 3: (4, 3), 4: (3, 2), 5: (16, 9), 6: (5, 4), 7: (2, 1)}

# Enum values from lib/jxl/cms/color_encoding_cms.h
COLORSPACE_RGB, COLORSPACE_GRAY, COLORSPACE_XYB, COLORSPACE_UNKNOWN = 0, 1, 2, 3
WHITEPOINT_D65, WHITEPOINT_CUSTOM = 1, 2
PRIMARIES_SRGB, PRIMARIES_CUSTOM = 1, 2
TF_709, TF_UNKNOWN, TF_LINEAR, TF_SRGB, TF_PQ, TF_DCI, TF_HLG = 1, 2, 8, 13, 16, 17, 18
INTENT_PERCEPTUAL, INTENT_RELATIVE = 0, 1

EC_ALPHA, EC_DEPTH, EC_SPOT_COLOR, EC_SELECTION_MASK, EC_BLACK, EC_CFA, EC_THERMAL = 0, 1, 2, 3, 4, 5, 6


# ===================================================================== SizeHeader
_SIZE_DIST = (BitsOffset(9, 1), BitsOffset(13, 1), BitsOffset(18, 1), BitsOffset(30, 1))


def _apply_ratio(ratio: int, ysize: int) -> int:
    num, den = _ASPECT_RATIOS[ratio]
    return ysize * num // den


def read_size_header(br: BitReader) -> tuple[int, int]:
    """Image dimensions. 'small' images (multiples of 8, <= 256) use 5 bits."""
    small = br.read_bool()
    ysize = (br.read(5) + 1) * 8 if small else read_u32(br, *_SIZE_DIST)
    ratio = br.read(3)
    if ratio == 0:
        xsize = (br.read(5) + 1) * 8 if small else read_u32(br, *_SIZE_DIST)
    else:
        xsize = _apply_ratio(ratio, ysize)
    return xsize, ysize


def write_size_header(bw: BitWriter, xsize: int, ysize: int) -> None:
    small = xsize % 8 == 0 and ysize % 8 == 0 and xsize <= 256 and ysize <= 256
    bw.write_bool(small)
    if small:
        bw.write(5, ysize // 8 - 1)
    else:
        write_u32(bw, ysize, *_SIZE_DIST)
    ratio = next((r for r in _ASPECT_RATIOS if _apply_ratio(r, ysize) == xsize), 0)
    bw.write(3, ratio)
    if ratio == 0:
        if small:
            bw.write(5, xsize // 8 - 1)
        else:
            write_u32(bw, xsize, *_SIZE_DIST)


def _read_preview_header(br: BitReader) -> tuple[int, int]:
    div8 = br.read_bool()
    d8 = (Val(16), Val(32), BitsOffset(5, 1), BitsOffset(9, 33))
    dn = (BitsOffset(6, 1), BitsOffset(8, 65), BitsOffset(10, 321), BitsOffset(12, 1345))
    ysize = read_u32(br, *d8) * 8 if div8 else read_u32(br, *dn)
    ratio = br.read(3)
    if ratio == 0:
        xsize = read_u32(br, *d8) * 8 if div8 else read_u32(br, *dn)
    else:
        xsize = _apply_ratio(ratio, ysize)
    return xsize, ysize


# ===================================================================== BitDepth
@dataclass
class BitDepth:
    floating_point: bool = False
    bits_per_sample: int = 8
    exponent_bits: int = 0

    @staticmethod
    def read(br: BitReader) -> "BitDepth":
        bd = BitDepth()
        bd.floating_point = br.read_bool()
        if not bd.floating_point:
            bd.bits_per_sample = read_u32(br, Val(8), Val(10), Val(12), BitsOffset(6, 1))
        else:
            bd.bits_per_sample = read_u32(br, Val(32), Val(16), Val(24), BitsOffset(6, 1))
            bd.exponent_bits = br.read(4) + 1
        return bd

    def write(self, bw: BitWriter) -> None:
        if self.floating_point:
            raise NotImplementedError("float samples are not supported by the encoder")
        bw.write_bool(False)
        write_u32(bw, self.bits_per_sample, Val(8), Val(10), Val(12), BitsOffset(6, 1))


# ===================================================================== ExtraChannelInfo
@dataclass
class ExtraChannelInfo:
    type: int = EC_ALPHA
    bit_depth: BitDepth = field(default_factory=BitDepth)
    dim_shift: int = 0
    name: str = ""
    alpha_associated: bool = False
    spot_color: tuple = (0.0, 0.0, 0.0, 0.0)  # linear RGB + solidity, for spot channels

    @staticmethod
    def read(br: BitReader) -> "ExtraChannelInfo":
        ec = ExtraChannelInfo()
        if br.read_bool():  # all_default: 8-bit unassociated alpha
            return ec
        ec.type = read_enum(br)
        ec.bit_depth = BitDepth.read(br)
        ec.dim_shift = read_u32(br, Val(0), Val(3), Val(4), BitsOffset(3, 1))
        ec.name = read_name(br)
        if ec.type == EC_ALPHA:
            ec.alpha_associated = br.read_bool()
        if ec.type == EC_SPOT_COLOR:
            ec.spot_color = tuple(read_f16(br) for _ in range(4))
        if ec.type == EC_CFA:
            read_u32(br, Val(1), Bits(2), BitsOffset(4, 3), BitsOffset(8, 19))
        if ec.type > EC_THERMAL:
            raise JxlError(f"unknown extra channel type {ec.type}")
        return ec

    def write(self, bw: BitWriter) -> None:
        is_default = (self.type == EC_ALPHA and self.bit_depth == BitDepth() and self.dim_shift == 0
                      and not self.name and not self.alpha_associated)
        if self.type == EC_SPOT_COLOR:
            raise NotImplementedError("spot colour channels cannot be written")
        bw.write_bool(is_default)
        if is_default:
            return
        write_enum(bw, self.type)
        self.bit_depth.write(bw)
        write_u32(bw, self.dim_shift, Val(0), Val(3), Val(4), BitsOffset(3, 1))
        write_name(bw, self.name)
        if self.type == EC_ALPHA:
            bw.write_bool(self.alpha_associated)
        if self.type not in (EC_ALPHA, EC_DEPTH, EC_SELECTION_MASK, EC_BLACK, EC_THERMAL):
            raise NotImplementedError("only simple extra channel types can be written")


# ===================================================================== ColorEncoding
@dataclass
class ColorEncoding:
    want_icc: bool = False
    color_space: int = COLORSPACE_RGB
    white_point: int = WHITEPOINT_D65
    primaries: int = PRIMARIES_SRGB
    have_gamma: bool = False
    gamma: int = 0
    transfer_function: int = TF_SRGB
    rendering_intent: int = INTENT_RELATIVE

    @property
    def is_gray(self) -> bool:
        return self.color_space == COLORSPACE_GRAY

    @staticmethod
    def read(br: BitReader) -> "ColorEncoding":
        ce = ColorEncoding()
        if br.read_bool():  # all_default: sRGB
            return ce
        ce.want_icc = br.read_bool()
        ce.color_space = read_enum(br)
        if not ce.want_icc:
            if ce.color_space != COLORSPACE_XYB:
                ce.white_point = read_enum(br)
                if ce.white_point == WHITEPOINT_CUSTOM:
                    _read_customxy(br)
            if ce.color_space not in (COLORSPACE_GRAY, COLORSPACE_XYB):
                ce.primaries = read_enum(br)
                if ce.primaries == PRIMARIES_CUSTOM:
                    for _ in range(3):
                        _read_customxy(br)
            # CustomTransferFunction (implicit for XYB)
            if ce.color_space != COLORSPACE_XYB:
                ce.have_gamma = br.read_bool()
                if ce.have_gamma:
                    ce.gamma = br.read(24)
                else:
                    ce.transfer_function = read_enum(br)
            ce.rendering_intent = read_enum(br)
        return ce

    def write(self, bw: BitWriter) -> None:
        if self == ColorEncoding():
            bw.write_bool(True)
            return
        if self.want_icc or self.have_gamma or self.white_point == WHITEPOINT_CUSTOM \
                or self.primaries == PRIMARIES_CUSTOM:
            raise NotImplementedError("only enumerated color encodings can be written")
        bw.write_bool(False)
        bw.write_bool(False)  # want_icc
        write_enum(bw, self.color_space)
        if self.color_space != COLORSPACE_XYB:
            write_enum(bw, self.white_point)
        if self.color_space not in (COLORSPACE_GRAY, COLORSPACE_XYB):
            write_enum(bw, self.primaries)
        if self.color_space != COLORSPACE_XYB:
            bw.write_bool(False)  # have_gamma
            write_enum(bw, self.transfer_function)
        write_enum(bw, self.rendering_intent)


def _read_customxy(br: BitReader) -> tuple[int, int]:
    d = (Bits(19), BitsOffset(19, 524288), BitsOffset(20, 1048576), BitsOffset(21, 2097152))
    return unpack_signed(read_u32(br, *d)), unpack_signed(read_u32(br, *d))


# ===================================================================== ImageMetadata
@dataclass
class AnimationHeader:
    tps_numerator: int = 100
    tps_denominator: int = 1
    num_loops: int = 0
    have_timecodes: bool = False


@dataclass
class ImageMetadata:
    orientation: int = 1
    have_preview: bool = False
    preview_size: tuple[int, int] | None = None
    have_animation: bool = False
    animation: AnimationHeader | None = None
    bit_depth: BitDepth = field(default_factory=BitDepth)
    modular_16bit_sufficient: bool = True
    extra_channels: list[ExtraChannelInfo] = field(default_factory=list)
    xyb_encoded: bool = True
    color_encoding: ColorEncoding = field(default_factory=ColorEncoding)

    @staticmethod
    def read(br: BitReader) -> "ImageMetadata":
        m = ImageMetadata()
        if br.read_bool():  # all_default (note: this implies xyb_encoded=True)
            return m
        extra_fields = br.read_bool()
        if extra_fields:
            m.orientation = br.read(3) + 1
            if br.read_bool():  # have_intrinsic_size
                read_size_header(br)
            m.have_preview = br.read_bool()
            if m.have_preview:
                m.preview_size = _read_preview_header(br)
            m.have_animation = br.read_bool()
            if m.have_animation:
                a = AnimationHeader()
                a.tps_numerator = read_u32(br, Val(100), Val(1000), BitsOffset(10, 1), BitsOffset(30, 1))
                a.tps_denominator = read_u32(br, Val(1), Val(1001), BitsOffset(8, 1), BitsOffset(10, 1))
                a.num_loops = read_u32(br, Val(0), Bits(3), Bits(16), Bits(32))
                a.have_timecodes = br.read_bool()
                m.animation = a
        m.bit_depth = BitDepth.read(br)
        m.modular_16bit_sufficient = br.read_bool()
        num_ec = read_u32(br, Val(0), Val(1), BitsOffset(4, 2), BitsOffset(12, 1))
        m.extra_channels = [ExtraChannelInfo.read(br) for _ in range(num_ec)]
        m.xyb_encoded = br.read_bool()
        m.color_encoding = ColorEncoding.read(br)
        if extra_fields:
            # ToneMapping bundle
            if not br.read_bool():
                read_f16(br)      # intensity_target
                read_f16(br)      # min_nits
                br.read_bool()    # relative_to_max_display
                read_f16(br)      # linear_below
        read_extensions(br)
        return m

    def write(self, bw: BitWriter) -> None:
        if self.orientation != 1 or self.have_preview or self.have_animation:
            raise NotImplementedError("orientation/preview/animation are not supported by the encoder")
        bw.write_bool(False)  # all_default
        bw.write_bool(False)  # extra_fields
        self.bit_depth.write(bw)
        bw.write_bool(self.modular_16bit_sufficient)
        write_u32(bw, len(self.extra_channels), Val(0), Val(1), BitsOffset(4, 2), BitsOffset(12, 1))
        for ec in self.extra_channels:
            ec.write(bw)
        bw.write_bool(self.xyb_encoded)
        self.color_encoding.write(bw)
        write_no_extensions(bw)


def read_custom_transform_data(br: BitReader, xyb_encoded: bool) -> None:
    """CustomTransformData: XYB matrix and upsampling weights (skipped)."""
    if br.read_bool():  # all_default
        return
    if xyb_encoded:
        if not br.read_bool():  # OpsinInverseMatrix.all_default
            for _ in range(9 + 3 + 4):
                read_f16(br)
    mask = br.read(3)
    for bit, count in ((1, 15), (2, 55), (4, 210)):
        if mask & bit:
            for _ in range(count):
                read_f16(br)


def write_custom_transform_data(bw: BitWriter) -> None:
    bw.write_bool(True)  # all_default


# ===================================================================== ICC
def skip_icc_stream(br: BitReader) -> bytes:
    """Read the entropy-coded ICC profile and return its *encoded* bytes.

    The profile is stored as a byte stream compressed with the regular
    entropy coder (41 contexts, ICCANSContext). libjxl then runs a further
    'unprediction' step (UnpredictICC in dec_icc.cc) to rebuild the real
    ICC bytes. That step only matters for colour management, not for pixel
    values, so it is not ported; we decode the bytes so we know where the
    stream ends.
    """
    from .entropy import decode_histograms, SymbolReader

    def byte_kind1(b):
        if 97 <= b <= 122 or 65 <= b <= 90:
            return 0
        if 48 <= b <= 57 or b in (46, 44):
            return 1
        if b == 0:
            return 2
        if b == 1:
            return 3
        if b < 16:
            return 4
        if b == 255:
            return 6
        if b > 240:
            return 5
        return 7

    def byte_kind2(b):
        if 97 <= b <= 122 or 65 <= b <= 90:
            return 0
        if 48 <= b <= 57 or b in (46, 44):
            return 1
        if b < 16:
            return 2
        if b > 240:
            return 3
        return 4

    enc_size = read_u64(br)
    if enc_size > 1 << 28:
        raise JxlError("ICC profile too large")
    code = decode_histograms(br, 41)
    reader = SymbolReader(code, br)
    out = bytearray()
    for i in range(enc_size):
        b1 = out[i - 1] if i > 0 else 0
        b2 = out[i - 2] if i > 1 else 0
        ctx = 0 if i <= 128 else 1 + byte_kind1(b1) + byte_kind2(b2) * 8
        out.append(reader.read(ctx) & 0xFF)
    if not reader.check_final_state():
        raise JxlError("corrupt ICC stream")
    return bytes(out)
