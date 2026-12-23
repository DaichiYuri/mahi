"""The optional ISOBMFF container (ISO/IEC 18181-2).

A .jxl file is either a bare codestream (starting with FF 0A) or a box
container starting with a 12-byte ``JXL `` signature box. In a container
the codestream lives in a ``jxlc`` box, or is split across ``jxlp`` boxes
(each starting with a 4-byte sequence number). Other boxes (Exif, XMP,
jbrd for JPEG reconstruction, ...) are metadata and are ignored here.
"""

from __future__ import annotations

from .bitstream import JxlError

CONTAINER_SIGNATURE = b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"


def extract_codestream(data: bytes) -> bytes:
    """Return the raw codestream from either a bare codestream or a container."""
    if data[:2] in (b"\xff\x0a", b"\xff\x4d"):
        return data
    if not data.startswith(CONTAINER_SIGNATURE):
        raise JxlError("not a .mahi or JPEG XL file")
    pos = 0
    parts: list[bytes] = []
    while pos < len(data):
        if pos + 8 > len(data):
            raise JxlError("truncated box header")
        size = int.from_bytes(data[pos:pos + 4], "big")
        btype = data[pos + 4:pos + 8]
        header = 8
        if size == 1:  # 64-bit size
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
            header = 16
        elif size == 0:  # box extends to end of file
            size = len(data) - pos
        if size < header or pos + size > len(data):
            raise JxlError("invalid box size")
        payload = data[pos + header:pos + size]
        if btype == b"jxlc":
            return payload
        if btype == b"jxlp":
            parts.append(payload[4:])
        pos += size
    if not parts:
        raise JxlError("container has no codestream box")
    return b"".join(parts)
