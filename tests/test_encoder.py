"""Tests for the numpy encoder parts, stamps, the libjxl fallback and JPEG input."""

import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mahi  # noqa: E402
from mahi.__main__ import main  # noqa: E402
from mahi import encoder  # noqa: E402
from mahi.ans_encode import AnsHistogram  # noqa: E402
from mahi.bitstream import BitReader, BitWriter  # noqa: E402
from mahi.encoder import encode_with_info  # noqa: E402
from mahi.entropy import read_ans_histogram  # noqa: E402
from mahi.modular.encode import ALL_PREDICTORS, Features  # noqa: E402
from mahi.modular.forward import _RCT_TYPES, forward_palette, forward_rct, palette_orders  # noqa: E402
from mahi.modular.image import Channel, ModularImage  # noqa: E402
from mahi.modular.predict import (NUM_PREDICTORS, WP_MODES, WeightedHeader, WeightedPredictor,  # noqa: E402
                                  neighbors, predict_one)
from mahi.modular.transforms import inverse_rct  # noqa: E402


def _to_image(a):
    a = np.asarray(a)
    a = a[..., None] if a.ndim == 2 else a
    return mahi.JxlImage(a.shape[1], a.shape[0], [a[..., c].tolist() for c in range(a.shape[2])],
                         8, 1 if a.shape[2] == 1 else 3, a.shape[2] == 4)


@pytest.mark.parametrize("w,h", [(1, 1), (1, 7), (2, 5), (9, 1), (23, 17)])
@pytest.mark.parametrize("top", [3, 60000])
@pytest.mark.parametrize("mode", range(len(WP_MODES)))
def test_features_match_the_decoder(w, h, top, mode):
    a = np.random.default_rng(w * h).integers(-top // 3, top, (h, w))
    f = Features(a)
    rows = a.tolist()
    wp = WeightedPredictor(WeightedHeader(mode), w)
    planes = {p: f.prediction(p, mode).tolist() for p in ALL_PREDICTORS}
    props = {p: f.prop(p, mode).tolist() for p in range(2, 16)}
    for y in range(h):
        prev9 = 0
        for x in range(w):
            W, N, NW, NE, WW, NN, NEE = neighbors(rows[y], rows[y - 1] if y else None,
                                                  rows[y - 2] if y > 1 else None, x, y, w)
            pred, err = wp.predict(x, y, N, W, NE, NW, NN)
            wp.update(rows[y][x], x, y)
            for p, plane in planes.items():
                assert plane[y][x] == predict_one(p, W, N, NN, NW, NE, WW, NEE, pred), (p, x, y)
            want = [y, x, abs(N), abs(W), N, W, W - prev9, W + N - NW, W - NW, NW - N, N - NE, N - NN, W - WW, err]
            assert [props[p][y][x] for p in range(2, 16)] == want
            prev9 = W + N - NW


def test_forward_rct_inverts():
    planes = list(np.random.default_rng(0).integers(0, 256, (3, 9, 11)))
    for t in _RCT_TYPES:
        im = ModularImage(11, 9, 8, 0)
        im.channels = [Channel(11, 9, rows=p.tolist()) for p in forward_rct(planes, t)]
        inverse_rct(im, 0, t)
        assert [c.rows for c in im.channels] == [p.tolist() for p in planes], t


# ------------------------------------------------------------ stamps
def _tiles():
    rng = np.random.default_rng(1)
    colors, tiles = rng.integers(0, 256, (5, 3)), rng.integers(0, 5, (4, 16, 16))
    return colors[np.block([[tiles[t] for t in row] for row in rng.integers(0, 4, (9, 10))])]


def _text():
    Image = pytest.importorskip("PIL.Image")
    from PIL import ImageDraw, ImageFont
    im = Image.new("L", (260, 100), 255)
    for i in range(5):
        ImageDraw.Draw(im).text((4, 3 + 19 * i), "the cat sat on the hat, then ate", fill=0,
                                font=ImageFont.load_default(14))
    return np.asarray(im)


@pytest.mark.parametrize("make", [_tiles, _text])
def test_stamps_are_found_and_lossless(make):
    img = _to_image(make())
    plain, data = mahi.encode(img, shapes=False, libjxl=False, mixing=False), mahi.encode(img, libjxl=False, mixing=False)
    out = mahi.decode(data)
    assert out.planes == img.planes
    assert out.shape_layer.stamps and len(data) < 0.9 * len(plain)  # plain has LZ77 copies
    rng = np.random.default_rng(2)
    for _ in range(40):  # damage must raise JxlError or decode to something, not crash
        bad = bytearray(data)
        bad[rng.integers(12, len(bad))] ^= 1 << int(rng.integers(8))
        try:
            mahi.decode(bytes(bad))
        except mahi.JxlError:
            pass


# ------------------------------------------------------------ libjxl
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_libjxl_fallback_is_used_and_needs_no_libjxl_to_read(channels, monkeypatch):
    pytest.importorskip("imagecodecs")
    rng = np.random.default_rng(3)
    a = np.clip(rng.normal(128, 30, (60, 70, channels)), 0, 255).astype(np.uint8)
    img = _to_image(a)
    import mahi.encoder as enc
    monkeypatch.setattr(enc, "encode_own", lambda image, **k: b"x" * 10 ** 6)
    data, how = encode_with_info(img)
    assert how == "libjxl" and data[:2] == b"\xff\x4d"
    monkeypatch.setitem(sys.modules, "imagecodecs", None)
    assert mahi.decode(data).planes == img.planes
    assert encode_with_info(img)[1] == "mahi"  # without imagecodecs


def _jpeg(size=(320, 200), mode="RGB"):
    Image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(4)
    a = rng.integers(0, 256, (25, 35, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(a).resize(size, Image.BICUBIC).convert(mode).save(out, "JPEG", quality=85)
    return out.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_cli_jpeg(tmp_path, mode, capsys):
    pytest.importorskip("imagecodecs")
    from PIL import Image
    src = tmp_path / "a.jpg"
    src.write_bytes(_jpeg(mode=mode))
    want = np.asarray(Image.open(src))
    out = str(tmp_path / "a.mahi")
    assert main(["encode", str(src)]) == 0
    assert os.path.getsize(out) < os.path.getsize(src)
    assert main(["info", out]) == 0
    assert main(["decode", out, str(tmp_path / "b.jpg")]) == 0
    assert (tmp_path / "b.jpg").read_bytes() == src.read_bytes()
    for flags in ([], ["--pixels"]):
        assert main(["encode", str(src), out, *flags]) == 0
        assert main(["decode", out, str(tmp_path / "b.png")]) == 0
        assert np.array_equal(np.asarray(Image.open(tmp_path / "b.png")), want)
    assert main(["decode", out, str(tmp_path / "c.jpg")]) == 1  # pixels only: no JPEG to restore


def test_jpeg_without_libjxl_becomes_pixels(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setitem(sys.modules, "imagecodecs", None)
    src = tmp_path / "a.jpeg"
    src.write_bytes(_jpeg((40, 30)))
    assert main(["encode", str(src)]) == 0
    img = mahi.decode((tmp_path / "a.mahi").read_bytes())
    assert np.array_equal(np.array(img.planes).transpose(1, 2, 0), np.asarray(Image.open(src)))


def test_all_predictors_are_offered():
    assert sorted(ALL_PREDICTORS) == list(range(NUM_PREDICTORS))


def test_histograms_with_runs_read_back():
    rng = np.random.default_rng(3)
    for trial in range(400):
        n = int(rng.integers(1, 257))
        counts = rng.integers(0, 200, n) * (rng.random(n) < rng.choice([0.02, 0.2, 0.9]))
        if trial % 3 == 0:  # runs of equal counts, not only of zeros
            a, b = sorted(rng.integers(0, n + 1, 2))
            counts[a:b] = rng.integers(0, 50)
        counts[-1] += 1
        h = AnsHistogram(counts.tolist())
        bw = BitWriter()
        bw.append(h.header)
        back = read_ans_histogram(BitReader(bw.getvalue() + bytes(8)))
        assert back + [0] * (len(h.freqs) - len(back)) == h.freqs, trial


def test_unused_symbols_are_cheap():
    counts = [1000] + [0] * 200 + [50, 30, 10]
    assert AnsHistogram(counts).header_bits < 100  # 5 bits each would be 1000


def test_palette_orders_are_permutations():
    planes = list(np.random.default_rng(1).integers(0, 4, (3, 20, 30)))
    _, colors, index = forward_palette(planes, 4096)
    orders = list(palette_orders(colors.a, index))
    assert len(orders) == 3
    for name, o in orders:
        assert sorted(o.tolist()) == list(range(colors.w)), name
    one = np.zeros((4, 4), dtype=np.int64)
    for name, o in palette_orders(np.array([[7]]), one):
        assert o.tolist() == [0], name


@pytest.mark.parametrize("jxl", [False, True])
def test_every_predictor_setting_decodes(monkeypatch, jxl):
    """Write plans with other weighted predictor parameters, not only the best one."""
    ic = pytest.importorskip("imagecodecs")
    y, x = np.mgrid[:40, :50]
    noise = np.random.default_rng(5).normal(0, 6, (40, 50, 3))
    a = np.clip(np.stack((x * 4, y * 5, x + y), -1) + noise, 0, 255).astype(np.uint8)
    write = encoder.FramePlan.write
    for mode in range(1, len(WP_MODES)):
        monkeypatch.setattr(encoder.FramePlan, "write", lambda plan, head: write(
            plan.variant(wp=mode, predictors=ALL_PREDICTORS), head))
        data = mahi.encode(_to_image(a), jxl=jxl, libjxl=False, palette=False, effort=1)
        assert mahi.decode(data).planes == _to_image(a).planes
        if jxl:
            assert np.array_equal(ic.jpegxl_decode(data), a)
