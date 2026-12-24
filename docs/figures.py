"""Draws the pictures in ARCHITECTURE.md from what the encoder really does.

    python docs/figures.py

Needs pillow and scikit-image. Each picture is encoded once and the winning plan
is caught just before it is written.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "bench")]
import bench  # noqa: E402
from mahi import encoder  # noqa: E402
from mahi.modular.forward import forward_palette  # noqa: E402
from mahi.smooth import SmoothLayer  # noqa: E402

INK, MUTED = (31, 41, 55), (107, 114, 128)
MARK = np.array((214, 69, 65), dtype=np.uint8)


# ------------------------------------------------------------------ helpers
def winning_plan(image, **options):
    """(FramePlan, file size) of the encoder's choice for ``image``."""
    caught = []
    write = encoder.FramePlan.write

    def catch(plan, head):
        caught.append(plan)
        return write(plan, head)

    encoder.FramePlan.write = catch
    try:
        size = len(encoder.encode_own(image, **options))
    finally:
        encoder.FramePlan.write = write
    return caught[-1], size


def layer_of(plan, smooth):
    return next(t.layer for t in plan.transforms
                if getattr(t, "layer", None) and isinstance(t.layer, SmoothLayer) == smooth)


def sheet(name, panels):
    """Save ``panels``, (title, note, RGB array) side by side, on white."""
    title, small = ImageFont.load_default(19), ImageFont.load_default(15)
    pad, top = 16, 58
    ims = [Image.fromarray(np.asarray(a, dtype=np.uint8)) for _, _, a in panels]
    out = Image.new("RGB", (sum(i.width + pad for i in ims) + pad, max(i.height for i in ims) + top + pad), "white")
    d = ImageDraw.Draw(out)
    x = pad
    for (head, note, _), im in zip(panels, ims):
        d.text((x, 8), head, fill=INK, font=title)
        d.text((x, 33), note, fill=MUTED, font=small)
        out.paste(im, (x, top))
        d.rectangle((x - 1, top - 1, x + im.width, top + im.height), outline=(209, 213, 219))
        x += im.width + pad
    out.save(os.path.join(HERE, "images", name), optimize=True)
    return name


def marked(mask):
    """White, with the pixels of ``mask`` in red."""
    return np.where(mask[..., None], MARK, np.uint8(255))


def indexed(image):
    """(colour of each palette entry, index of each pixel)"""
    _, palette, index = forward_palette([np.array(p, dtype=np.int64) for p in image.planes], 4096)
    return palette.a.T, index


# ------------------------------------------------------------------ figures
def shapes():
    source = bench.shapes_flat()
    image = bench.to_image(source)
    plan, size = winning_plan(image)
    layer = layer_of(plan, False)
    colors, index = indexed(image)
    canvas = np.array(layer.paint(*source.size))
    wrong = canvas != index
    return sheet("shapes.png", [
        ("Image", f"{source.width}x{source.height}, {len(colors)} colours", source),
        ("Painted layer", f"{len(layer.shapes)} shapes", colors[canvas]),
        ("Left for the pixel coder", f"{wrong.sum():,} of {wrong.size:,} pixels, file {size:,} bytes", marked(wrong)),
    ])


def stamps():
    source = bench.text_page()
    image = bench.to_image(source)
    plan, size = winning_plan(image)
    layer = layer_of(plan, False)
    colors, index = indexed(image)
    wrong = np.array(layer.paint(*source.size)) != index
    s = layer.stamps
    cell = max(max(z) for z in s.sizes) + 3
    grid = np.full((4 * cell, 4 * cell, 3), 255, dtype=np.uint8)
    cells = np.array(s.sheet)
    y = 0
    for i, (w, h) in enumerate(s.sizes[:16]):
        pic = cells[y:y + h, :w]
        y += h
        gy, gx = i // 4 * cell + 1, i % 4 * cell + 1
        grid[gy:gy + h, gx:gx + w] = np.where((pic > 0)[..., None], colors[np.maximum(pic - 1, 0)], 235)
    grid = grid.repeat(4, 0).repeat(4, 1)
    return sheet("stamps.png", [
        ("Image", f"{source.width}x{source.height} text", source),
        ("Stamps", f"{len(s.sizes)} pictures, enlarged", grid),
        ("Left for the pixel coder", f"{len(s.places)} uses, {wrong.sum():,} pixels left, {size:,} bytes", marked(wrong)),
    ])


def smooth():
    source = bench.shapes_box_aa()
    plan, _ = winning_plan(bench.to_image(source))
    layer = layer_of(plan, True)
    a = np.array(source).astype(int)
    canvas = np.array(layer.paint(*source.size)).transpose(1, 2, 0)
    error = np.abs(a - canvas).max(-1)
    # Enlarge the window with the most soft edges among those that were fitted well.
    soft = np.pad(np.abs(np.diff(a.sum(-1), axis=1)) > 0, ((0, 0), (0, 1)))
    h, w = 50, 66
    y, x = max(((y, x) for y in range(0, a.shape[0] - h, 5) for x in range(0, a.shape[1] - w, 5)
                if (error[y:y + h, x:x + w] < 16).mean() > 0.99),
               key=lambda p: soft[p[0]:p[0] + h, p[1]:p[1] + w].sum())
    win = np.s_[y:y + h, x:x + w]
    exact = (error == 0).mean() * 100

    def enlarged(v):
        return v[win].repeat(6, 0).repeat(6, 1)

    return sheet("smooth.png", [
        ("Image, enlarged", "edge pixels are blends", enlarged(a)),
        ("Painted layer, enlarged", f"{len(layer.shapes)} shapes in all, in 1/16 pixel", enlarged(canvas)),
        ("Wrong pixels, whole image", f"{exact:.1f}% are exact", marked(error > 0)),
    ])


def contexts():
    from skimage import data
    crop = Image.fromarray(data.astronaut()[0:320, 96:416])
    plan, size = winning_plan(bench.to_image(crop))
    unit = next(u for u in plan.everything if not u.is_meta)
    ctx, val = plan.tree.symbols(unit)
    shape = unit.channels[unit.ci].a.shape
    size_of = np.where(val & 1, (val + 1) >> 1, val >> 1).reshape(shape)
    _, cluster = np.unique(plan.data_enc.cmap[ctx], return_inverse=True)  # those of this channel
    # Darker: the context's average prediction error is larger.
    mean = np.bincount(cluster, size_of.ravel()) / np.bincount(cluster)
    rank = np.argsort(np.argsort(mean))[cluster].reshape(shape) / max(1, len(mean) - 1)
    leaves, groups = plan.tree.num_leaves, len(np.unique(plan.data_enc.cmap))
    error = 255 - np.minimum(255, size_of * 10)
    return sheet("contexts.png", [
        ("Image", f"{crop.width}x{crop.height} photo", crop),
        ("Prediction error", "first channel, 10 times darker", np.stack([error] * 3, -1)),
        ("Contexts", f"dark = expects big errors ({leaves} leaves, {groups} codes)",
         np.stack([255 - rank * 225] * 3, -1)),
    ])


def copies():
    source = bench.ui_screen()
    plan, size = winning_plan(bench.to_image(source))
    literal = plan._literal(plan.data_enc)
    left = next(m for u, m in zip(plan.everything, literal) if not u.is_meta).reshape(source.height, source.width)
    return sheet("copies.png", [
        ("Image", f"{source.width}x{source.height} screen", source),
        ("Not copied", f"{left.sum():,} of {left.size:,} pixels, file {size:,} bytes", marked(left)),
    ])


FIGURES = [shapes, stamps, smooth, contexts, copies]


def draw(i):
    return FIGURES[i]()


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "images"), exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for done in pool.map(draw, range(len(FIGURES))):
            print(done)
