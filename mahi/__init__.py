"""mahi: lossless JPEG XL (modular) coding plus a layer of fitted shapes.

    >>> import mahi
    >>> img = mahi.decode(open("in.mahi", "rb").read())
    >>> data = mahi.encode(img)
"""
from .bitstream import JxlError
from .decoder import JxlImage, decode



def encode(image: JxlImage, **options) -> bytes:
    """Losslessly encode ``image``; see :func:`mahi.encoder.encode` for the options."""
    from .encoder import encode as run  # needs numpy, which decoding does not
    return run(image, **options)


__all__ = ["JxlError", "JxlImage", "decode", "encode"]
