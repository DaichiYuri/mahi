"""The smooth (antialiased) layer: rendering, bitstream, fitting, damage."""

import os
import random
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mahi
from mahi import smoothfit
from mahi.bitstream import BitReader, BitWriter, JxlError
from mahi.smooth import OUTLINE, OVAL, ROUNDED, SmoothLayer, SmoothShape, _coverage_rows


def _random_shape(rnd, channels=3):
    kind = rnd.randrange(3)
    x, y = rnd.randint(-300, 1000), rnd.randint(-300, 900)
    w, h = rnd.randint(1, 900), rnd.randint(1, 900)
    p = {ROUNDED: lambda: [x, y, x + w, y + h, rnd.randint(0, min(w, h) // 2)],
         OVAL: lambda: [x, y, w, h, rnd.randint(-90, 90)],
         OUTLINE: lambda: [rnd.randint(-200, 1100) for _ in range(2 * rnd.randint(3, 9))]}[kind]()
    return SmoothShape(kind, [rnd.randint(0, 255) for _ in range(channels)], p)


def test_encoder_and_decoder_render_the_same():
    rnd = random.Random(1)
    for _ in range(120):
        s = _random_shape(rnd)
        got = np.zeros((41, 57), dtype=np.int64)
        for y, x, cover in _coverage_rows(s, 57, 41):
            got[y, x:x + len(cover)] = cover
        assert (got == smoothfit.coverage(s, 0, 0, 57, 41)).all(), s
        assert got.min() >= 0 and got.max() <= 256


def test_coverage_is_the_area():
    box = SmoothShape(ROUNDED, (1,), (24, 40, 200, 136, 0))
    assert smoothfit.coverage(box, 0, 0, 20, 20).sum() == (200 - 24) * (136 - 40)
    disc = SmoothShape(OVAL, (1,), (320, 320, 240, 240, 0))
    assert abs(smoothfit.coverage(disc, 0, 0, 40, 40).sum() / (np.pi * 240 ** 2) - 1) < 0.002


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_bitstream_roundtrip(channels):
    rnd = random.Random(channels)
    shapes = [_random_shape(rnd, channels) for _ in range(30)]
    layer = SmoothLayer(range(channels), shapes, 8, channels == 4)
    bw = BitWriter()
    layer.write(bw)
    back = SmoothLayer.read(BitReader(bw.getvalue()))
    assert back.shapes == shapes and back.background == layer.background
    assert back.paint(20, 20) == layer.paint(20, 20)


def _scene(alpha):
    s = 8
    im = Image.new("RGBA" if alpha else "RGB", (220 * s, 160 * s), (0, 0, 0, 0) if alpha else (250, 250, 245))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8 * s, 8 * s, 150 * s, 150 * s), 30 * s, fill=(88, 86, 214))
    d.ellipse((90 * s, 40 * s, 210 * s, 120 * s), fill=(240, 90, 60))
    d.polygon([(40 * s, 30 * s), (45 * s, 120 * s), (120 * s, 77 * s)], fill=(20, 160, 90))
    a = np.array(im.resize((220, 160), Image.BOX))
    return mahi.JxlImage(220, 160, [a[..., c].tolist() for c in range(a.shape[2])], 8, a.shape[2] - alpha, alpha)


@pytest.mark.parametrize("alpha", [0, 1])
def test_fits_an_antialiased_scene(alpha):
    img = _scene(alpha)
    planes = [np.array(p, dtype=np.int64) for p in img.planes]
    layer = smoothfit.find_smooth(planes, 8, bool(alpha))
    assert len(layer.shapes) == 3
    off = np.abs(np.array(layer.paint(220, 160)) - np.array(planes)).max(0)
    assert (off > 8).mean() < 0.005
    data = mahi.encode(img, libjxl=False, mixing=False)
    assert mahi.decode(data).planes == img.planes


def test_layer_in_a_file_is_used_and_survives_damage(monkeypatch):
    img = _scene(0)
    # Noise makes hard-edged coding poor, so the smooth layer wins.
    rnd = np.random.default_rng(0)
    img.planes = [np.clip(np.array(p) + rnd.integers(-2, 3, (160, 220)), 0, 255).tolist() for p in img.planes]
    clean = smoothfit.find_smooth([np.array(p, dtype=np.int64) for p in _scene(0).planes], 8, False)
    monkeypatch.setattr(smoothfit, "find_smooth", lambda *a: clean)
    data = mahi.encode(img, libjxl=False, mixing=False)
    out = mahi.decode(data)
    assert out.planes == img.planes and out.smooth_layer.shapes == clean.shapes
    rnd = random.Random(3)
    for _ in range(12):
        bad = bytearray(data)
        bad[rnd.randrange(20, 160)] ^= 1 << rnd.randrange(8)
        try:
            mahi.decode(bytes(bad))
        except JxlError:
            pass
