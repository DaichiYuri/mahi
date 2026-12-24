"""Compare .mahi with other codecs, in bytes.

    python bench/codecs.py [image files or names of synthetic images ...] [--jobs 5]

Every lossless result is decoded and compared with the source; "-" means the codec
is missing, cannot store the image, or did not return it exactly. JPEG is lossy (quality 95) and only
there for scale. The .mahi column is this package's own encoder without the libjxl
fallback. Needs pillow and imagecodecs.
"""

import argparse
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

import bench
from bench import mahi


def _pil(im, fmt, **options):
    f = io.BytesIO()
    im.save(f, fmt, **options)
    return f.getvalue()


def _unpil(data, mode):
    return np.asarray(Image.open(io.BytesIO(data)).convert(mode))


def _codecs(im, a):
    import imagecodecs as ic

    def jxl(e):
        return lambda: ic.jpegxl_encode(a, lossless=True, effort=e)

    return {
        "PNG": (lambda: _pil(im, "PNG", optimize=True), lambda d: _unpil(d, im.mode)),
        "WebP": (lambda: _pil(im, "WEBP", lossless=True, quality=100, method=6, exact=True),
                 lambda d: _unpil(d, im.mode)),
        "AVIF": (lambda: ic.avif_encode(a, level=100, speed=0), ic.avif_decode),
        "JPEG-LS": (lambda: ic.jpegls_encode(a), ic.jpegls_decode),
        "JPEG 2000": (lambda: ic.jpeg2k_encode(a, reversible=True, level=0), ic.jpeg2k_decode),
        "JXL e7": (jxl(7), ic.jpegxl_decode),
        "JXL e9": (jxl(9), ic.jpegxl_decode),
        "JXL e10": (jxl(10), ic.jpegxl_decode),
    }


NAMES = ["JPG q95 (lossy)", "PNG", "WebP", "AVIF", "JPEG-LS", "JPEG 2000", "JXL e7", "JXL e9", "JXL e10", ".mahi"]


def run(item):
    im = getattr(bench, item)() if hasattr(bench, item) else Image.open(item)
    img = bench.to_image(im)
    a = np.array(img.planes, dtype=np.uint8).transpose(1, 2, 0)
    a = np.ascontiguousarray(a[..., 0] if a.shape[2] == 1 else a)
    im = Image.fromarray(a)
    sizes = {"JPG q95 (lossy)": len(_pil(im.convert("L" if im.mode == "L" else "RGB"), "JPEG", quality=95, optimize=True))}
    for name, (encode, decode) in _codecs(im, a).items():
        try:
            data = encode()
            if np.array_equal(np.asarray(decode(data)).reshape(a.shape), a):
                sizes[name] = len(data)
        except Exception:
            pass
    t = time.time()
    data = mahi.encode(img, libjxl=False)
    t1 = time.time()
    if mahi.decode(data).planes != img.planes:
        raise AssertionError(f"{item}: .mahi is not lossless")
    sizes[".mahi"] = len(data)
    return os.path.basename(item), im.size, sizes, t1 - t, time.time() - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    print("| image | size | " + " | ".join(NAMES) + " | encode s | decode s |")
    print("|---|---|" + "--:|" * (len(NAMES) + 2))
    with ProcessPoolExecutor(args.jobs) as ex:
        for name, size, sizes, enc, dec in ex.map(run, args.images or [f.__name__ for f in bench.SYNTHETIC]):
            cells = [str(sizes.get(n, "-")) for n in NAMES]
            print(f"| {name} | {size[0]}x{size[1]} | " + " | ".join(cells) + f" | {enc:.1f} | {dec:.1f} |", flush=True)


if __name__ == "__main__":
    main()
