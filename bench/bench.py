"""Compare .mahi with and without shapes, and with libjxl.

    python bench/bench.py [image files ...] [--jobs 4]

Without files it generates a small synthetic set. Every .mahi file is decoded
again and checked against the source pixels. Needs pillow; the libjxl columns
need imagecodecs. mahi is pure Python, so keep images around 512x512.
"""

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mahi  # noqa: E402

W, H = 400, 300


def _draw(mode="RGB", bg=(245, 245, 240)):
    im = Image.new(mode, (W, H), bg)
    return im, ImageDraw.Draw(im)


def shapes_flat(n=25, scale=1):
    rnd = random.Random(7)
    im = Image.new("RGB", (W * scale, H * scale), (245, 245, 240))
    d = ImageDraw.Draw(im)
    for i in range(n):
        c = tuple(rnd.choice((20, 90, 160, 230)) for _ in range(3))
        x, y, a, b = (rnd.randint(0, W - 60), rnd.randint(0, H - 60),
                      rnd.randint(15, 110), rnd.randint(15, 110))
        box = [v * scale for v in (x, y, x + a, y + b)]
        kind = i % 4
        if kind == 0:
            d.rectangle(box, fill=c)
        elif kind == 1:
            d.ellipse([box[0], box[1], box[0] + a * scale, box[1] + a * scale], fill=c)
        elif kind == 2:
            d.ellipse(box, fill=c)
        else:
            d.polygon([(rnd.randint(x, x + a) * scale, rnd.randint(y, y + b) * scale)
                       for _ in range(3)], fill=c)
    return im


def shapes_antialiased():
    return shapes_flat(scale=4).resize((W, H), Image.LANCZOS)


def bar_chart():
    im, d = _draw(bg=(255, 255, 255))
    rnd = random.Random(3)
    d.line((30, 10, 30, 270), fill=0)
    d.line((30, 270, 390, 270), fill=0)
    for i in range(12):
        d.rectangle((40 + i * 29, 270 - rnd.randint(20, 240), 60 + i * 29, 269), fill=(40, 110, 190))
        d.text((44 + i * 29, 276), str(i), fill=0, font=ImageFont.load_default(10))
    return im


def text_page():
    im, d = _draw(bg=(255, 255, 255))
    rnd = random.Random(5)
    f = ImageFont.load_default(12)
    for i in range(18):
        line = " ".join("".join(rnd.choice("etaoinshrdlu") for _ in range(rnd.randint(2, 9)))
                        for _ in range(9))
        d.text((10, 8 + i * 16), line, fill=(0, 0, 0), font=f)
    return im


def dots_grid():
    im, d = _draw(bg=(255, 255, 255))
    for y in range(9):
        for x in range(12):
            d.ellipse((12 + x * 32, 12 + y * 32, 32 + x * 32, 32 + y * 32),
                      fill=(200, 60, 60) if (x * y) % 3 else (60, 60, 200))
    return im


def noisy_shapes():
    a = np.array(shapes_flat())
    rng = np.random.default_rng(1)
    m = rng.random(a.shape[:2]) < 0.02
    a[m] = (0, 0, 0)
    return Image.fromarray(a)


def photo_like():
    rng = np.random.default_rng(2)
    a = np.array(Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)).resize((W, H), Image.BICUBIC))
    return Image.fromarray(np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8))


SYNTHETIC = [shapes_flat, shapes_antialiased, bar_chart, dots_grid, noisy_shapes, text_page, photo_like]


def to_image(im: Image.Image) -> mahi.JxlImage:
    if im.mode not in ("L", "RGB", "RGBA"):
        im = im.convert("RGBA" if "transparency" in im.info or "A" in im.mode else "RGB")
    a = np.asarray(im)
    a = a[..., None] if a.ndim == 2 else a
    nc = 1 if a.shape[2] == 1 else 3
    return mahi.JxlImage(im.width, im.height, [a[..., c].tolist() for c in range(a.shape[2])],
                         8, nc, a.shape[2] == 4)


def run(item):
    name = item if isinstance(item, str) else item.__name__
    im = Image.open(item) if isinstance(item, str) else item()
    img = to_image(im)
    t0 = time.time()
    plain = len(mahi.encode(img, shapes=False))
    t1 = time.time()
    data = mahi.encode(img)
    t2 = time.time()
    out = mahi.decode(data)
    assert out.planes == img.planes, name
    n = len(out.shape_layer.shapes) if out.shape_layer else 0
    lib = [0, 0]
    try:
        import imagecodecs
        a = np.array(img.planes, dtype=np.uint8).transpose(1, 2, 0).squeeze()
        lib = [len(imagecodecs.jpegxl_encode(a, lossless=True, effort=e)) for e in (7, 9)]
    except ImportError:
        pass
    return (os.path.basename(name), f"{im.width}x{im.height}", plain, len(data), n, *lib,
            t1 - t0, max(0.0, t2 - t1 - (t1 - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    print("| image | size | no shapes | .mahi | saved | shapes | libjxl e7 | libjxl e9 | encode s | shapes s |")
    print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    with ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(run, args.files or SYNTHETIC):
            print("| {} | {} | {} | {} | {:.1%} | {} | {} | {} | {:.1f} | {:.1f} |".format(
                *r[:4], 1 - r[3] / r[2], *r[4:]), flush=True)


if __name__ == "__main__":
    main()
