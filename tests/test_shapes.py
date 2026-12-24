"""Tests for the shape layer: rasteriser, storage, fitting and the .mahi format."""

import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mahi  # noqa: E402
from mahi.__main__ import main  # noqa: E402
from mahi.bitstream import BitReader, BitWriter  # noqa: E402
from mahi.imageio import write_image  # noqa: E402
from mahi.shapes import (CIRCLE, ELLIPSE, POLYGON, RECT, Shape, ShapeLayer, Stamps, _cos_sin,  # noqa: E402
                         shape_bits)


def _pixels(shape, w, h):
    return {(x, y) for y, a, b in shape.spans(w, h) for x in range(a, b)}


def _image(shapes, w=120, h=90, colors=((250, 250, 250), (200, 30, 30), (20, 60, 180), (0, 0, 0))):
    index = ShapeLayer(0, shapes, 2, 7).paint(w, h)
    return mahi.JxlImage(w, h, [[[colors[i][c] for i in row] for row in index] for c in range(3)])


SCENE = [Shape(CIRCLE, 1, (120, 120, 90)), Shape(RECT, 2, (45, 20, 50, 60)),
         Shape(POLYGON, 3, (60, 30, 90, 40, 66, 75))]


# ------------------------------------------------------------ rasteriser
def test_circle_and_ellipse_match_the_formula():
    rnd = random.Random(1)
    for _ in range(150):
        cx, cy = rnd.randint(0, 160), rnd.randint(0, 160)
        a, b, k = rnd.randint(1, 90), rnd.randint(1, 90), rnd.randrange(64)
        c, s = _cos_sin(k)
        circle, ellipse = set(), set()
        for y in range(40):
            for x in range(40):
                dx, dy = 4 * x - cx, 4 * y - cy
                if dx * dx + dy * dy <= a * a:
                    circle.add((x, y))
                u, v = dx * c + dy * s, dy * c - dx * s
                if u * u * b * b + v * v * a * a <= a * a * b * b * 4096 ** 2:
                    ellipse.add((x, y))
        assert _pixels(Shape(CIRCLE, 1, (cx, cy, a)), 40, 40) == circle
        assert _pixels(Shape(ELLIPSE, 1, (cx, cy, a, b, k)), 40, 40) == ellipse


def test_cos_sin_table():
    for k in range(64):
        c, s = _cos_sin(k)
        assert (c, s) == (round(4096 * math.cos(math.pi * k / 64)), round(4096 * math.sin(math.pi * k / 64)))


def test_polygon_matches_half_planes():
    rnd = random.Random(2)
    for _ in range(200):
        p = [rnd.randint(-5, 30) for _ in range(6)]
        tri = [(p[0], p[1]), (p[2], p[3]), (p[4], p[5])]

        def side(a, b, x, y):
            return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])

        if side(*tri[:2], *tri[2]) == 0:
            continue
        want = set()
        for y in range(25):
            for x in range(25):
                d = [side(tri[i], tri[(i + 1) % 3], x, y) for i in range(3)]
                if min(d) >= 0 or max(d) <= 0:
                    want.add((x, y))
        assert _pixels(Shape(POLYGON, 1, p), 25, 25) == want


# ------------------------------------------------------------ storage
def test_layer_bitstream_roundtrip():
    rnd = random.Random(3)
    shapes = []
    for i in range(100):
        kind = rnd.randrange(4)
        x, y = rnd.randint(0, 400), rnd.randint(0, 400)
        params = {RECT: (x, y, rnd.randint(1, 3), 4), CIRCLE: (x, y, rnd.randint(1, 3)),
                  ELLIPSE: (x, y, rnd.randint(1, 2047), 9, rnd.randrange(64)),
                  POLYGON: [rnd.randint(0, 511) for _ in range(2 * rnd.randint(3, 34))]}[kind]
        shapes.append(Shape(kind, rnd.randrange(16), params))
    bw = BitWriter()
    ShapeLayer(5, shapes, 4, 9).write(bw)
    back = ShapeLayer.read(BitReader(bw.getvalue()))
    assert back.background == 5 and back.shapes == shapes


def test_repeated_size_is_cheaper():
    a, b = Shape(CIRCLE, 1, (40, 40, 12)), Shape(CIRCLE, 1, (90, 40, 12))
    assert shape_bits(b, 4, 9, {CIRCLE: (11,)}) < shape_bits(a, 4, 9, {})


# ------------------------------------------------------------ whole files
def test_scene_uses_shapes_and_shrinks():
    img = _image(SCENE)
    plain, data = mahi.encode(img, shapes=False, libjxl=False, mixing=False), mahi.encode(img, libjxl=False, mixing=False)
    assert data[:2] == b"\xff\x4d" and len(data) < 0.7 * len(plain)
    out = mahi.decode(data)
    assert out.planes == img.planes
    # Painting the fitted layer alone reproduces almost the whole picture.
    assert 3 <= len(out.shape_layer.shapes) <= 5


@pytest.mark.parametrize("kind", ["noise_on_shapes", "multi_group", "grey", "rgba", "random"])
def test_forced_shapes_are_lossless(kind):
    rnd = random.Random(4)
    if kind == "multi_group":
        img = _image(SCENE + [Shape(RECT, 1, (200, 50, 90, 20))], w=300, h=100)
    elif kind == "random":
        img = _image([], w=30, h=20)
        img.planes = [[[rnd.choice((0, 9, 255)) for _ in range(30)] for _ in range(20)]] * 3
    else:
        img = _image(SCENE)
    if kind == "noise_on_shapes":
        for _ in range(300):
            x, y = rnd.randrange(img.width), rnd.randrange(img.height)
            for p in img.planes:
                p[y][x] = 77
    elif kind == "grey":
        img = mahi.JxlImage(img.width, img.height, img.planes[:1], num_color_channels=1)
    elif kind == "rgba":
        img.planes.append([[255 if x > 20 else 0 for x in range(img.width)] for _ in range(img.height)])
        img.has_alpha = True
    data = mahi.encode(img, shapes=True)
    out = mahi.decode(data)
    assert out.planes == img.planes and out.shape_layer is not None
    own = [len(mahi.encode(img, libjxl=False, mixing=False, shapes=s)) for s in (None, False)]
    assert own[0] <= own[1]


def test_shapes_are_rejected_in_plain_jxl():
    data = mahi.encode(_image(SCENE), shapes=True)
    with pytest.raises(mahi.JxlError):
        mahi.decode(b"\xff\x0a" + data[2:])
    with pytest.raises(ValueError):
        mahi.encode(_image(SCENE), shapes=True, jxl=True)


def test_file_without_shapes_is_jxl_with_another_signature():
    img = _image(SCENE)
    assert (mahi.encode(img, shapes=False, libjxl=False, mixing=False)[2:]
            == mahi.encode(img, jxl=True, libjxl=False)[2:])


def test_damaged_files_never_crash_the_decoder():
    img = _image(SCENE)
    data = mahi.encode(img, shapes=True)
    for cut in range(2, len(data), 7):
        with pytest.raises(mahi.JxlError):
            mahi.decode(data[:cut])
    rnd = random.Random(5)
    for _ in range(60):
        bad = bytearray(data)
        bad[rnd.randrange(12, len(bad))] ^= 1 << rnd.randrange(8)
        try:
            mahi.decode(bytes(bad))
        except mahi.JxlError:
            pass


def test_cli(tmp_path, capsys):
    src, back = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    write_image(src, _image(SCENE))
    assert main(["encode", src]) == 0
    assert main(["decode", str(tmp_path / "a.mahi"), back]) == 0
    assert open(src, "rb").read() == open(back, "rb").read()
    assert main(["info", str(tmp_path / "a.mahi")]) == 0
    assert "circle" in capsys.readouterr().out
    assert main(["encode", src, str(tmp_path / "a.txt")]) == 1


def test_renumbered_layer_paints_the_renumbered_values():
    stamps = Stamps([(2, 2)], [(0, 1, 1), (0, 6, 3)], [[1, 0], [4, 2]])
    layer = ShapeLayer(2, [Shape(RECT, 3, (0, 0, 5, 4)), Shape(CIRCLE, 1, (24, 20, 9))], 2, 5, stamps)
    rank = [300, 1, 0, 2]
    other = layer.renumbered(rank)
    assert other.paint(10, 8) == [[rank[v] for v in row] for row in layer.paint(10, 8)]
    bw = BitWriter()
    other.write(bw)
    back = ShapeLayer.read(BitReader(bw.getvalue() + bytes(8)))
    back.stamps.sheet = other.stamps.sheet
    assert back.paint(10, 8) == other.paint(10, 8)
