"""mahi: lossless JPEG XL (modular) coding plus a layer of fitted shapes.

    >>> import mahi
    >>> img = mahi.decode(open("in.mahi", "rb").read())
    >>> data = mahi.encode(img)
"""
from .bitstream import JxlError
from .decoder import JxlImage, decode
from .encoder import encode

__all__ = ["JxlError", "JxlImage", "decode", "encode"]
