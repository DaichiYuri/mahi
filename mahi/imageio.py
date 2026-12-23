"""Minimal pure-Python PNG and PNM (PGM/PPM/PAM) reading and writing.

The goal is a dependency-free command-line tool, not a full image library.
PNG support covers non-interlaced images with bit depth 8 or 16, colour
types grey, grey+alpha, RGB, RGBA and 8-bit palette; zlib comes from the
standard library.
"""

from __future__ import annotations

import struct
import zlib

from .decoder import JxlImage

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ===================================================================== PNG
def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(data: bytes) -> JxlImage:
    """Decode a PNG into a :class:`JxlImage` (planes of integer samples)."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("not a PNG file")
    pos = 8
    idat = bytearray()
    palette = trns = None
    width = height = depth = ctype = 0
    while pos < len(data):
        length, ctype_tag = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype_tag == b"IHDR":
            width, height, depth, ctype, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if interlace:
                raise ValueError("interlaced PNG is not supported")
        elif ctype_tag == b"PLTE":
            palette = [tuple(chunk[i:i + 3]) for i in range(0, len(chunk), 3)]
        elif ctype_tag == b"tRNS":
            trns = chunk
        elif ctype_tag == b"IDAT":
            idat += chunk
        elif ctype_tag == b"IEND":
            break
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    if depth not in (8, 16) or (ctype == 3 and depth != 8):
        raise ValueError(f"unsupported PNG bit depth {depth}")
    bpp = channels * depth // 8
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    prev = bytearray(stride)
    planes = [[] for _ in range(channels)]
    for y in range(height):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        # Undo the PNG row filter.
        if f == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                ul = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], ul)) & 255
        prev = line
        if depth == 16:
            vals = list(struct.unpack(f">{width * channels}H", bytes(line)))
        else:
            vals = list(line)
        for c in range(channels):
            planes[c].append(vals[c::channels])
    if ctype == 3:  # expand palette to RGB(A)
        idx = planes[0]
        has_t = trns is not None
        alpha = list(trns) + [255] * (len(palette) - len(trns)) if has_t else None
        planes = [[[palette[i][c] for i in row] for row in idx] for c in range(3)]
        if has_t:
            planes.append([[alpha[i] for i in row] for row in idx])
        channels = len(planes)
    nc = 1 if channels <= 2 else 3
    return JxlImage(width, height, planes, depth, nc, channels in (2, 4))


def write_png(img: JxlImage, bits: int | None = None) -> bytes:
    """Encode a :class:`JxlImage` as PNG (8 or 16 bits; other depths rescaled)."""
    # Colour planes plus alpha (other extra channels cannot be stored in PNG).
    alpha = img.alpha_plane()
    planes = img.planes[:img.num_color_channels] + ([alpha] if alpha is not None else [])
    nch = len(planes)
    if img.num_color_channels == 1:
        ctype = 0 if nch == 1 else 4
    else:
        ctype = 2 if nch == 3 else 6
    src_bits = img.bits_per_sample
    if img.float_samples:
        out_bits = 16
    else:
        out_bits = bits or (8 if src_bits <= 8 else 16)
    out_max = (1 << out_bits) - 1

    def conv(v):
        if img.float_samples:
            v = 0.0 if v < 0 else (1.0 if v > 1 else v)
            return int(v * out_max + 0.5)
        if src_bits == out_bits:
            return v
        return (v * out_max + ((1 << src_bits) - 1) // 2) // ((1 << src_bits) - 1)

    raw = bytearray()
    fmt = ">" + ("H" if out_bits == 16 else "B") * (img.width * nch)
    for y in range(img.height):
        raw.append(0)  # filter type None
        row = [conv(planes[c][y][x]) for x in range(img.width) for c in range(nch)]
        raw += struct.pack(fmt, *row)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + \
            struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", img.width, img.height, out_bits, ctype, 0, 0, 0)
    return (PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + chunk(b"IEND", b""))


# ===================================================================== PNM
def _pnm_tokens(data: bytes):
    """Yield header tokens of a P5/P6 file, skipping comments; returns offset."""
    tokens, i = [], 2
    while len(tokens) < 3:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(int(data[i:j]))
        i = j
    return tokens, i + 1


def read_pnm(data: bytes) -> JxlImage:
    """Read binary PGM (P5) or PPM (P6), 8 or 16 bits."""
    magic = data[:2]
    if magic not in (b"P5", b"P6"):
        raise ValueError("only binary PGM/PPM (P5/P6) are supported")
    (w, h, maxval), off = _pnm_tokens(data)
    nch = 1 if magic == b"P5" else 3
    bits = maxval.bit_length()
    if (1 << bits) - 1 != maxval:
        raise ValueError("PNM maxval must be 2**n - 1")
    n = w * h * nch
    if maxval > 255:
        vals = struct.unpack(f">{n}H", data[off:off + 2 * n])
    else:
        vals = data[off:off + n]
    planes = [[list(vals[(y * w) * nch + c:(y + 1) * w * nch:nch]) for y in range(h)]
              for c in range(nch)]
    return JxlImage(w, h, planes, bits, nch, False)


def write_pnm(img: JxlImage) -> bytes:
    """Write PGM/PPM (alpha is dropped)."""
    nch = img.num_color_channels
    maxval = (1 << img.bits_per_sample) - 1
    head = f"{'P5' if nch == 1 else 'P6'}\n{img.width} {img.height}\n{maxval}\n".encode()
    fmt = ">" + ("H" if maxval > 255 else "B") * (img.width * nch)
    body = bytearray()
    for y in range(img.height):
        body += struct.pack(fmt, *[img.planes[c][y][x] for x in range(img.width) for c in range(nch)])
    return head + bytes(body)


def read_with_pillow(data: bytes) -> JxlImage:
    """JPEG, WebP, BMP, GIF, ...: decoded to the pixels a PNG of it would hold."""
    import io
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("unsupported input format (install pillow for more than PNG and PNM)") from None
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        if im.mode in ("1", "L"):
            im = im.convert("L")
        elif "A" in im.getbands() or "transparency" in im.info:
            im = im.convert("RGBA")
        elif im.mode in ("RGB", "P", "CMYK", "YCbCr"):
            im = im.convert("RGB")
        else:
            raise ValueError(f"unsupported pixel format {im.mode}")
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"unsupported or damaged image: {exc}") from None
    raw, n, w = im.tobytes(), len(im.getbands()), im.width
    planes = [[list(raw[y * w * n + c:(y + 1) * w * n:n]) for y in range(im.height)] for c in range(n)]
    return JxlImage(w, im.height, planes, 8, 1 if n == 1 else 3, n == 4)


def read_image(path: str) -> JxlImage:
    return read_image_bytes(open(path, "rb").read())


def read_image_bytes(data: bytes) -> JxlImage:
    if data.startswith(PNG_SIGNATURE):
        return read_png(data)
    if data[:2] in (b"P5", b"P6"):
        return read_pnm(data)
    return read_with_pillow(data)


def write_image(path: str, img: JxlImage) -> None:
    lower = path.lower()
    if not lower.endswith((".png", ".pgm", ".ppm", ".pnm")):
        raise ValueError(f"{path}: can only write PNG, PGM and PPM")
    if lower.endswith((".pgm", ".ppm", ".pnm")):
        data = write_pnm(img)
    else:
        data = write_png(img)
    with open(path, "wb") as f:
        f.write(data)
