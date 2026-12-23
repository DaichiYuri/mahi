"""Header field encodings (lib/jxl/fields.cc, lib/jxl/field_encodings.h).

JPEG XL headers are built from a handful of variable-length primitives:

* ``Bits(n)``     - a plain n-bit unsigned integer.
* ``U32(d0..d3)`` - a 2-bit selector picks one of four distributions; each
  distribution is "constant value" or "n extra bits plus an offset".
* ``U64``         - a variable-length integer for values of any size.
* ``F16``         - an IEEE half-precision float.
* ``Bool``        - one bit.
* ``Enum``        - a U32 with a fixed distribution set.

A U32 distribution is represented here as a ``(nbits, offset)`` tuple:
``Val(v)`` is ``(0, v)``, ``Bits(n)`` is ``(n, 0)`` and
``BitsOffset(n, o)`` is ``(n, o)``.
"""

from __future__ import annotations

import struct

from .bitstream import BitReader, BitWriter, JxlError


def Val(v: int) -> tuple[int, int]:
    return (0, v)


def Bits(n: int) -> tuple[int, int]:
    return (n, 0)


def BitsOffset(n: int, offset: int) -> tuple[int, int]:
    return (n, offset)


# ---------------------------------------------------------------- U32
def read_u32(br: BitReader, d0, d1, d2, d3) -> int:
    """Read a U32: 2 selector bits, then that distribution's extra bits."""
    nbits, offset = (d0, d1, d2, d3)[br.read(2)]
    return offset + br.read(nbits)


def write_u32(bw: BitWriter, value: int, d0, d1, d2, d3) -> None:
    """Write a U32 using the cheapest distribution that can hold ``value``."""
    best = None
    for sel, (nbits, offset) in enumerate((d0, d1, d2, d3)):
        if offset <= value < offset + (1 << nbits) and (best is None or nbits < best[1]):
            best = (sel, nbits, offset)
    if best is None:
        raise ValueError(f"value {value} cannot be encoded with this U32 distribution")
    sel, nbits, offset = best
    bw.write(2, sel)
    bw.write(nbits, value - offset)


# ---------------------------------------------------------------- U64
def read_u64(br: BitReader) -> int:
    """Read a U64: selector 0 -> 0, 1 -> 1..16, 2 -> 17..272, 3 -> varint."""
    sel = br.read(2)
    if sel == 0:
        return 0
    if sel == 1:
        return 1 + br.read(4)
    if sel == 2:
        return 17 + br.read(8)
    # Selector 3: 12 bits, then groups of 8 bits (each preceded by a
    # "continue" bit), with a final group of 4 bits at shift 60.
    value = br.read(12)
    shift = 12
    while br.read(1):
        if shift == 60:
            value |= br.read(4) << shift
            break
        value |= br.read(8) << shift
        shift += 8
    return value


def write_u64(bw: BitWriter, value: int) -> None:
    if value == 0:
        bw.write(2, 0)
    elif value <= 16:
        bw.write(2, 1)
        bw.write(4, value - 1)
    elif value <= 272:
        bw.write(2, 2)
        bw.write(8, value - 17)
    else:
        bw.write(2, 3)
        bw.write(12, value & 0xFFF)
        value >>= 12
        shift = 12
        while value:
            bw.write(1, 1)
            if shift == 60:
                # The last group has only 4 bits and no "continue" bit.
                bw.write(4, value & 0xF)
                return
            bw.write(8, value & 0xFF)
            value >>= 8
            shift += 8
        bw.write(1, 0)


# ---------------------------------------------------------------- F16
def read_f16(br: BitReader) -> float:
    bits = br.read(16)
    if (bits >> 10) & 0x1F == 31:
        raise JxlError("F16 infinity/NaN is not allowed")
    return struct.unpack("<e", bits.to_bytes(2, "little"))[0]


def write_f16(bw: BitWriter, value: float) -> None:
    bw.write(16, int.from_bytes(struct.pack("<e", value), "little"))


# ---------------------------------------------------------------- Enum
_ENUM_DIST = (Val(0), Val(1), BitsOffset(4, 2), BitsOffset(6, 18))


def read_enum(br: BitReader) -> int:
    """Enums are U32(Val(0), Val(1), BitsOffset(4, 2), BitsOffset(6, 18))."""
    return read_u32(br, *_ENUM_DIST)


def write_enum(bw: BitWriter, value: int) -> None:
    write_u32(bw, value, *_ENUM_DIST)


# ---------------------------------------------------------------- Extensions
def read_extensions(br: BitReader) -> None:
    """Read (and skip) a bundle's extension block.

    ``extensions`` is a U64 bitmask; for each set bit a U64 gives the size in
    bits of that extension's payload. A decoder that does not know the
    extensions just skips the total number of bits.
    """
    mask = read_u64(br)
    total = 0
    while mask:
        total += read_u64(br)
        mask &= mask - 1
    br.skip_bits(total)


def write_no_extensions(bw: BitWriter) -> None:
    write_u64(bw, 0)


# ---------------------------------------------------------------- signed ints
def unpack_signed(u: int) -> int:
    """Zig-zag decode: 0,1,2,3,4 -> 0,-1,1,-2,2 (lib/jxl/pack_signed.h)."""
    return (u >> 1) if not (u & 1) else -((u + 1) >> 1)


def pack_signed(s: int) -> int:
    """Zig-zag encode, the inverse of :func:`unpack_signed`."""
    return 2 * s if s >= 0 else -2 * s - 1


def read_name(br: BitReader) -> str:
    """Names (frame names, extra channel names) are a length plus bytes."""
    n = read_u32(br, Val(0), Bits(4), BitsOffset(5, 16), BitsOffset(10, 48))
    return bytes(br.read(8) for _ in range(n)).decode("utf-8", errors="replace")


def write_name(bw: BitWriter, name: str) -> None:
    raw = name.encode("utf-8")
    write_u32(bw, len(raw), Val(0), Bits(4), BitsOffset(5, 16), BitsOffset(10, 48))
    for b in raw:
        bw.write(8, b)
