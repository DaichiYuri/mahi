"""Optional help from libjxl, through the ``imagecodecs`` package.

* :func:`libjxl_encode`: the fallback for images its encoder handles better. The
  result is a normal lossless codestream, so decoding does not need libjxl.
* JPEG files: libjxl can repack a JPEG's own coefficients about 20% smaller and
  restore the original file exactly. That uses the lossy half of JPEG XL, which
  this package does not implement, so reading these files does need libjxl.
"""

from __future__ import annotations

from .bitstream import JxlError
from .container import extract_codestream
from .decoder import JxlImage, decode

JPEG_SIGNATURE = b"\xff\x4a"  # then a JPEG XL container that holds a repacked JPEG


def _imagecodecs():
    try:
        import imagecodecs
        return imagecodecs if imagecodecs.JPEGXL.available else None
    except ImportError:
        return None


def libjxl_encode(image: JxlImage, effort: int = 2, below: float = float("inf")) -> bytes | None:
    """A lossless codestream from libjxl of fewer than ``below`` bytes, or None.

    It is decoded again and compared, so a wrong result is never returned.
    """
    data = _raw_encode(image, 5 if effort == 1 else 9)
    if data is None or len(data) >= below:
        return None
    try:
        back = decode(data)
    except JxlError:
        return None
    same = (back.planes == image.planes and back.bits_per_sample == image.bits_per_sample
            and back.num_color_channels == image.num_color_channels and back.has_alpha == image.has_alpha)
    return data if same else None


def libjxl_size(image: JxlImage) -> int | None:
    """Quick estimate of the lossless size of ``image``."""
    data = _raw_encode(image, 4)
    return None if data is None else len(data)


def _raw_encode(image: JxlImage, effort: int) -> bytes | None:
    lib = _imagecodecs()
    if lib is None or image.bits_per_sample not in (8, 16):
        return None
    import numpy as np
    a = np.array(image.planes, dtype=np.uint8 if image.bits_per_sample == 8 else np.uint16)
    a = a[0] if len(a) == 1 else np.ascontiguousarray(a.transpose(1, 2, 0))
    try:
        return extract_codestream(bytes(lib.jpegxl_encode(a, lossless=True, effort=effort)))
    except (JxlError, lib.JpegxlError, ValueError):
        return None


# ---------------------------------------------------------------- JPEG files
def pack_jpeg(jpeg: bytes) -> bytes | None:
    """Repack a JPEG file without loss, or None if that is not possible."""
    lib = _imagecodecs()
    if lib is None:
        return None
    try:
        data = bytes(lib.jpegxl_encode_jpeg(jpeg, usecontainer=True))
        if bytes(lib.jpegxl_decode_jpeg(data)) != jpeg:
            return None
    except (lib.JpegxlError, ValueError):
        return None
    return JPEG_SIGNATURE + data


def _need_libjxl():
    lib = _imagecodecs()
    if lib is None:
        raise JxlError("this .mahi file holds a repacked JPEG; reading it needs the imagecodecs package")
    return lib


def unpack_jpeg(data: bytes) -> bytes:
    """The original JPEG file inside a file made by :func:`pack_jpeg`."""
    lib = _need_libjxl()
    try:
        return bytes(lib.jpegxl_decode_jpeg(data[2:]))
    except (lib.JpegxlError, ValueError) as exc:
        raise JxlError(f"damaged repacked JPEG: {exc}") from exc


def decode_jpeg_pixels(data: bytes) -> JxlImage:
    """The pixels of a file made by :func:`pack_jpeg`."""
    from .imageio import read_image_bytes
    return read_image_bytes(unpack_jpeg(data))
