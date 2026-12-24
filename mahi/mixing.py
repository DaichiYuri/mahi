"""Files coded by context mixing: their format, and when to use them.

graphics.py codes images with repeated colours, photo.py all others. Both predict
every bit from many statistics that encoder and decoder learn alike, so nothing
about the image is sent in advance. They make small files, but decoding takes as
long as encoding.

A file is::

    FF 4E       signature
    1 byte      high 4 bits: 4 coded by photo.py (1: the same with one plane after the
                other), 3 by graphics.py (2: by its earlier version, which graphics2.py
                reads; 0: an early test);
                then flags: 1 RGB, 2 has alpha, 4 all pixels are grey, 8 alpha is 255 everywhere
    varint x 2  width - 1 and height - 1, 7 bits per byte, lowest first
    ...         the coded pixels, without channels that the flags imply
    4 bytes     CRC-32 of the decoded planes, big-endian
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from itertools import chain

from .bitstream import JxlError
from .decoder import JxlImage
from .headers import MIXED_SIGNATURE

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
LIMIT = 22713          # largest logit, in units of 1/2048
MAX_PIXELS = 1 << 24   # a damaged header must not ask for more
SMALL = 10_000         # images of so few pixels are always tried as graphics; for others:
MAX_COLORS = 0.125     # not with more distinct colours per pixel than this
MAX_NEW = 0.5          # nor if more of the pixels than this differ from all their neighbours
MAX_SAMPLES = 3_000_000  # try photo.py on at most so many, about three minutes
MAX_WORK = 4_000_000   # nor with more yes/no questions; this many take about two minutes
RGB, ALPHA, GREY, OPAQUE = 1, 2, 4, 8
PHOTO1, GRAPHICS2, GRAPHICS, PHOTO = 1, 2, 3, 4  # 1 and 2 are only read


@lru_cache(None)
def _tables():
    """(logit of p / 65536, its inverse, adaptation rates, confidence), integers only."""
    ln = [0, 0]  # in units of 2**-40; ln(n + 1) - ln(n) = 2 atanh(1 / (2n + 1))
    for n in range(1, 65536):
        m = 2 * n + 1
        t = s = (1 << 41) // m
        k = 3
        while t:
            t //= m * m
            s += t // k
            k += 2
        ln.append(ln[n] + s)
    logit = [0] + [(ln[p] - ln[65536 - p] + (1 << 28)) >> 29 for p in range(1, 65536)]
    logit[0] = logit[1]
    squash = []
    p = 1
    for t in range(-LIMIT, LIMIT + 1):
        while p < 65535 and logit[p] < t:
            p += 1
        squash.append(p)
    return (logit, squash, [655360 // (10 * n + 16) for n in range(256)],
            [65536 * 2 * n // (2 * n + 3) for n in range(256)])


def _mix(h: int, v: int) -> int:
    h = ((h ^ v) * GOLDEN) & M64
    return h ^ (h >> 29)


class TooLong(Exception):
    pass


def write_mixed(image: JxlImage, below: float = float("inf"), method: int = GRAPHICS) -> bytes | None:
    """The file for ``image``, coded as graphics or as a photo.

    None if it would not be shorter than ``below`` bytes.
    """
    if not can_mix(image):
        raise ValueError("context mixing needs 8-bit grey or RGB, optionally with alpha, up to 2**24 pixels")
    flags, planes = _simplify(image)
    head = MIXED_SIGNATURE + bytes([method << 4 | flags]) + _varint(image.width - 1) + _varint(image.height - 1)
    try:
        if method == PHOTO:
            from .photo import encode_planes  # needs numpy
            body = encode_planes(planes, below - len(head) - 4)
        else:
            from .graphics import encode_colors
            body = encode_colors(_pack(planes), image.width, image.height, len(planes), below - len(head) - 4)
    except TooLong:
        return None
    data = head + body + _checksum(image.planes)
    return data if len(data) < below else None


def read_mixed(data: bytes) -> JxlImage:
    """Decode a file from :func:`write_mixed`."""
    if len(data) < 10 or data[:2] != MIXED_SIGNATURE:
        raise JxlError("truncated .mahi file")
    flags = data[2]
    method = flags >> 4
    if method == 0:
        raise JxlError("this .mahi file was made by a test version of mahi; please encode the image again")
    if method not in (PHOTO1, GRAPHICS2, GRAPHICS, PHOTO):
        raise JxlError("this .mahi file needs a newer version of mahi")
    w, pos = _read_varint(data, 3)
    h, pos = _read_varint(data, pos)
    w, h = w + 1, h + 1
    if w * h > MAX_PIXELS or flags & GREY and not flags & RGB or flags & OPAQUE and not flags & ALPHA:
        raise JxlError("invalid .mahi header")
    colored = 3 if flags & RGB and not flags & GREY else 1
    stored = colored + (flags & (ALPHA | OPAQUE) == ALPHA)
    if method in (PHOTO1, PHOTO):
        from .photo import decode_planes
        planes = decode_planes(data[pos:-4], w, h, stored, together=method == PHOTO)
    else:
        if method == GRAPHICS:
            from .graphics import decode_colors
        else:
            from .graphics2 import decode_colors
        colors = decode_colors(data[pos:-4], w, h, stored)
        planes = [[[v >> 8 * c & 255 for v in colors[y * w:y * w + w]] for y in range(h)] for c in range(stored)]
    alpha = planes[colored:]
    color = planes[:colored]
    if flags & GREY:
        color = [[row[:] for row in color[0]] for _ in range(3)]
    if flags & OPAQUE:
        alpha = [[[255] * w for _ in range(h)]]
    planes = color + alpha
    if _checksum(planes) != data[-4:]:
        raise JxlError("damaged .mahi file: the checksum does not match")
    return JxlImage(w, h, planes, 8, len(color), bool(alpha), extra_channel_types=[0] * len(alpha))


def can_mix(image: JxlImage) -> bool:
    nc, extra = image.num_color_channels, image.num_channels - image.num_color_channels
    return (image.bits_per_sample == 8 and not image.float_samples and nc in (1, 3) and extra in (0, 1)
            and image.extra_channel_types in ([], [0]) and image.width * image.height <= MAX_PIXELS)


def few_colors(image: JxlImage) -> bool:
    """Is this more like a graphic than like a photo?"""
    colors = set(zip(*(chain.from_iterable(p) for p in image.planes)))
    return len(colors) <= max(MAX_COLORS * image.width * image.height, 256)


def worth_as_photo(image: JxlImage) -> bool:
    return can_mix(image) and image.width * image.height * len(_simplify(image)[1]) <= MAX_SAMPLES


def worth_mixing(image: JxlImage) -> bool:
    """A quick guess whether graphics.py may win in reasonable time."""
    if not can_mix(image):
        return False
    if image.width * image.height <= SMALL:
        return True
    if not few_colors(image):
        return False
    _, planes = _simplify(image)
    w, colors = image.width, _pack(planes)
    new = sum(v != left and v != up and v != before and v != after for v, left, up, before, after in zip(
        colors[w:], colors[w - 1:], colors, [None] + colors, colors[1:]))
    return new <= MAX_NEW * len(colors) and len(colors) // 10 + 8 * len(planes) * new <= MAX_WORK


def _simplify(image: JxlImage):
    """(flags, planes that must be stored)"""
    nc = image.num_color_channels
    color, alpha = image.planes[:nc], image.planes[nc:]
    flags = 0
    if nc == 3:
        flags |= RGB
        if color[0] == color[1] == color[2]:
            flags |= GREY
            color = color[:1]
    if alpha:
        flags |= ALPHA
        if all(v == 255 for row in alpha[0] for v in row):
            flags |= OPAQUE
            alpha = []
    return flags, color + alpha


def _pack(planes) -> list[int]:
    out = [v for row in planes[0] for v in row]
    for c in range(1, len(planes)):
        out = [a | v << 8 * c for a, v in zip(out, (v for row in planes[c] for v in row))]
    return out


def _checksum(planes) -> bytes:
    crc = 0
    for p in planes:
        for row in p:
            crc = zlib.crc32(bytes(row), crc)
    return crc.to_bytes(4, "big")


def _varint(v: int) -> bytes:
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    out.append(v)
    return bytes(out)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    v = 0
    for i in range(4):
        if pos >= len(data):
            break
        v |= (data[pos] & 127) << 7 * i
        pos += 1
        if data[pos - 1] < 128:
            return v, pos
    raise JxlError("invalid .mahi header")
