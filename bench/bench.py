"""Compare .mahi with and without shapes, and with libjxl.

    python bench/bench.py [image files ...] [--jobs 4]

Without files it generates a small synthetic set. Every .mahi file is decoded
again and checked against the source pixels. Needs pillow; the libjxl columns
need imagecodecs. mahi is Python, so keep images around 512x512. The .mahi column is
this package's own encoder; the real encoder falls back to libjxl when that is
smaller.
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


def shapes_box_aa():
    """Antialiased by area, as browsers and vector programs do."""
    return shapes_flat(scale=8).resize((W, H), Image.BOX)


def icon_box_aa():
    s = 8
    im = Image.new("RGBA", (256 * s, 256 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8 * s, 8 * s, 248 * s, 248 * s), 52 * s, fill=(88, 86, 214, 255))
    d.ellipse((60 * s, 60 * s, 196 * s, 196 * s), fill=(255, 255, 255, 255))
    d.polygon([(110 * s, 92 * s), (110 * s, 164 * s), (166 * s, 128 * s)], fill=(88, 86, 214, 255))
    return im.resize((256, 256), Image.BOX)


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


def text_antialiased():
    im, d = _draw("L", 255)
    rnd = random.Random(6)
    f = ImageFont.load_default(15)
    for i in range(14):
        d.text((8, 6 + i * 20), " ".join("".join(rnd.choice("etaoinshrdlu") for _ in range(rnd.randint(2, 9)))
                                         for _ in range(7)), fill=0, font=f)
    return im


def ui_screen():
    im, d = _draw(bg=(243, 244, 246))
    f = ImageFont.load_default(11)
    d.rectangle((0, 0, W, 32), fill=(31, 41, 55))
    d.text((10, 10), "Dashboard   Orders   Customers   Settings", fill=(255, 255, 255), font=f)
    for i in range(6):
        x, y = 12 + (i % 3) * 128, 46 + (i // 3) * 122
        d.rounded_rectangle((x, y, x + 118, y + 110), 8, fill=(255, 255, 255), outline=(209, 213, 219))
        d.text((x + 10, y + 10), ("Revenue", "Orders", "Refunds")[i % 3], fill=(107, 114, 128), font=f)
        d.rounded_rectangle((x + 10, y + 78, x + 70, y + 98), 5, fill=(37, 99, 235))
        d.text((x + 20, y + 82), "Details", fill=(255, 255, 255), font=f)
    return im


def gradient():
    y, x = np.mgrid[:H, :W]
    return Image.fromarray(np.stack((x * 255 // W, y * 255 // H, (x + y) * 255 // (W + H)), -1).astype(np.uint8))


def line_plot():
    im, d = _draw(bg=(255, 255, 255))
    x = np.arange(30, 390)
    for k, c in enumerate(((214, 39, 40), (31, 119, 180), (44, 160, 44))):
        d.line(list(zip(x.tolist(), (150 + 90 * np.sin(x / (18 + 9 * k)) * np.cos(x / 90)).tolist())), fill=c, width=2)
    for i in range(0, 361, 40):
        d.line((30 + i, 20, 30 + i, 270), fill=(220, 220, 220))
    return im


def pixel_art():
    rng = np.random.default_rng(4)
    tiles = rng.integers(0, 6, (8, 16, 16))
    pal = rng.integers(0, 256, (6, 3), dtype=np.uint8)
    grid = rng.integers(0, 8, (18, 25))
    return Image.fromarray(pal[np.block([[tiles[t] for t in row] for row in grid])])


def transparent_logo():
    im = Image.new("RGBA", (W * 4, H * 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((400, 200, 1200, 1000), fill=(20, 120, 220, 255))
    d.ellipse((600, 400, 1000, 800), fill=(255, 255, 255, 255))
    return im.resize((W, H), Image.LANCZOS)


SYNTHETIC = [shapes_flat, shapes_antialiased, shapes_box_aa, icon_box_aa, bar_chart, dots_grid, noisy_shapes, text_page, photo_like,
             text_antialiased, ui_screen, gradient, line_plot, pixel_art, transparent_logo]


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
    plain = len(mahi.encode(img, shapes=False, libjxl=False))
    t1 = time.time()
    data = mahi.encode(img, libjxl=False)
    t2 = time.time()
    out = mahi.decode(data)
    t3 = time.time()
    assert out.planes == img.planes, name
    layer = out.shape_layer
    n = f"{len(layer.shapes)}+{len(layer.stamps.places) if layer.stamps else 0}" if layer else "-"
    lib = [0, 0]
    try:
        import imagecodecs
        a = np.array(img.planes, dtype=np.uint8).transpose(1, 2, 0).squeeze()
        lib = [len(imagecodecs.jpegxl_encode(a, lossless=True, effort=e)) for e in (7, 9)]
    except ImportError:
        pass
    return (os.path.basename(name), f"{im.width}x{im.height}", plain, len(data), n, *lib,
            t1 - t0, max(0.0, t2 - t1 - (t1 - t0)), t3 - t2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    print("| image | size | no shapes | .mahi | saved | shapes+stamps | libjxl e7 | libjxl e9 | encode s | shapes s | decode s |")
    print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    with ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(run, args.files or SYNTHETIC):
            print("| {} | {} | {} | {} | {:.1%} | {} | {} | {} | {:.1f} | {:.1f} | {:.1f} |".format(
                *r[:4], 1 - r[3] / r[2], *r[4:]), flush=True)


if __name__ == "__main__":
    main()
