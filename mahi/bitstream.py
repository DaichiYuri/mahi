"""Bit-level reading and writing.

JPEG XL packs bits LSB-first: the first bit of the stream is the lowest bit of
the first byte, and a multi-bit integer is stored with its lowest bit first.
This matches libjxl's ``BitReader`` (lib/jxl/dec_bit_reader.h) and
``BitWriter`` (lib/jxl/enc_bit_writer.h).
"""

from __future__ import annotations


class JxlError(Exception):
    """Raised when a codestream is malformed or uses an unsupported feature."""


class BitReader:
    """Reads little-endian, LSB-first bit fields from a bytes object.

    The reader keeps a small integer ``_buf`` holding up to ~64 bits that
    have been loaded from ``data`` but not yet consumed. Reading past the
    end of the data returns zero bits (like libjxl) and sets ``overrun``.
    Callers check that with :meth:`check_bounds` at sensible points.
    """

    __slots__ = ("data", "start", "end", "pos", "_buf", "_nbits")

    def __init__(self, data: bytes, start: int = 0, end: int | None = None):
        self.data = data
        self.start = start
        self.end = len(data) if end is None else end
        self.pos = start  # next byte to load into the buffer
        self._buf = 0
        self._nbits = 0

    # -- core primitives ---------------------------------------------------
    def _refill(self, n: int) -> None:
        """Make sure at least ``n`` bits are buffered (zero-padded at EOF)."""
        while self._nbits < n:
            chunk = self.data[self.pos:min(self.pos + 8, self.end)]
            if chunk:
                self._buf |= int.from_bytes(chunk, "little") << self._nbits
                self._nbits += 8 * len(chunk)
                self.pos += len(chunk)
            else:
                # Past the end: pretend there are zero bytes, but remember it
                # by advancing pos beyond end (see ``overrun``).
                self._nbits += 64
                self.pos += 8

    def read(self, n: int) -> int:
        """Read an ``n``-bit unsigned integer (n may be 0)."""
        if n == 0:
            return 0
        if self._nbits < n:
            self._refill(n)
        v = self._buf & ((1 << n) - 1)
        self._buf >>= n
        self._nbits -= n
        return v

    def peek(self, n: int) -> int:
        """Return the next ``n`` bits without consuming them."""
        if self._nbits < n:
            self._refill(n)
        return self._buf & ((1 << n) - 1)

    def consume(self, n: int) -> None:
        """Drop ``n`` bits that were previously peeked."""
        if self._nbits < n:
            self._refill(n)
        self._buf >>= n
        self._nbits -= n

    def read_bool(self) -> bool:
        return self.read(1) == 1

    # -- positioning -------------------------------------------------------
    @property
    def bits_consumed(self) -> int:
        """Number of bits consumed since ``start``."""
        return (self.pos - self.start) * 8 - self._nbits

    @property
    def overrun(self) -> bool:
        """True if we have read beyond ``end``."""
        return self.bits_consumed > (self.end - self.start) * 8

    def check_bounds(self, what: str = "data") -> None:
        if self.overrun:
            raise JxlError(f"unexpected end of stream while reading {what}")

    def skip_bits(self, n: int) -> None:
        while n > 0:
            k = min(n, 32)
            self.read(k)
            n -= k

    def jump_to_byte_boundary(self) -> None:
        """Skip to the next byte boundary; padding bits must be zero."""
        rem = self.bits_consumed % 8
        if rem:
            if self.read(8 - rem) != 0:
                raise JxlError("non-zero padding bits before byte boundary")

    def byte_position(self) -> int:
        """Absolute offset in ``data`` of the next unread byte (must be aligned)."""
        if self.bits_consumed % 8:
            raise JxlError("reader is not byte aligned")
        return self.start + self.bits_consumed // 8


class BitWriter:
    """Accumulates LSB-first bit fields into a bytearray."""

    __slots__ = ("out", "_acc", "_nacc")

    def __init__(self) -> None:
        self.out = bytearray()
        self._acc = 0   # pending bits not yet forming a whole byte
        self._nacc = 0  # number of pending bits (always < 8 between calls)

    def write(self, nbits: int, value: int) -> None:
        """Append the low ``nbits`` bits of ``value``."""
        if nbits == 0:
            return
        if value < 0 or value >> nbits:
            raise ValueError(f"value {value} does not fit in {nbits} bits")
        self._acc |= value << self._nacc
        self._nacc += nbits
        if self._nacc >= 8:
            nbytes = self._nacc >> 3
            self.out += (self._acc & ((1 << (nbytes * 8)) - 1)).to_bytes(nbytes, "little")
            self._acc >>= nbytes * 8
            self._nacc &= 7

    def write_bool(self, b: bool) -> None:
        self.write(1, 1 if b else 0)

    @property
    def bits_written(self) -> int:
        return len(self.out) * 8 + self._nacc

    def zero_pad_to_byte(self) -> None:
        if self._nacc:
            self.write(8 - self._nacc, 0)

    def append(self, other: "BitWriter") -> None:
        """Append all bits of ``other`` (which may end mid-byte)."""
        if self._nacc == 0:
            self.out += other.out
        else:
            for b in other.out:
                self.write(8, b)
        self.write(other._nacc, other._acc)

    def append_bytes(self, data: bytes) -> None:
        if self._nacc:
            raise ValueError("append_bytes requires byte alignment")
        self.out += data

    def getvalue(self) -> bytes:
        """Return the bytes written so far, zero-padding the last byte."""
        if self._nacc:
            return bytes(self.out) + bytes([self._acc])
        return bytes(self.out)
