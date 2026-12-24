"""Tests for mahi. Run with:  python -m pytest -n 4 tests

* Decoding files produced by libjxl's cjxl (tests/data/*_e7.jxl) must give
  exactly the pixels stored next to them.
* Encoding then decoding must be lossless at every effort.
* If ``imagecodecs`` (with libjxl) is installed, libjxl must also decode
  mahi's output exactly.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

import mahi  # noqa: E402
from mahi.bitstream import BitReader, BitWriter  # noqa: E402
from mahi.decoder import JxlImage  # noqa: E402
from mahi.fields import read_u64, write_u64  # noqa: E402
from mahi.imageio import read_png, write_png  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")


def _pixels(img: JxlImage):
    """Interleaved list of samples, row-major, like numpy's (h, w, c)."""
    return [img.planes[c][y][x] for y in range(img.height) for x in range(img.width)
            for c in range(img.num_channels)]


def _make_image(w, h, nc, alpha, bits, kind, seed=1):
    rnd = random.Random(seed)
    m = (1 << bits) - 1
    planes = []
    for c in range(nc + alpha):
        if kind == "noise":
            rows = [[rnd.randint(0, m) for _ in range(w)] for _ in range(h)]
        elif kind == "smooth":
            rows = [[min(m, ((x * 7 + y * 3 + c * 50) * m) // (w * 7 + h * 3 + 150)
                         + rnd.randint(0, 2)) for x in range(w)] for y in range(h)]
        else:  # few colours: blocks
            pal = [rnd.randint(0, m) for _ in range(5)]
            rows = [[pal[((x // 6) + (y // 5) * 3 + c) % 5] for x in range(w)] for y in range(h)]
        planes.append(rows)
    return JxlImage(w, h, planes, bits, nc, bool(alpha))


# ------------------------------------------------------------ primitives
def test_bit_roundtrip():
    bw = BitWriter()
    vals = [(1, 1), (5, 17), (32, 0xDEADBEEF), (13, 4095), (0, 0), (7, 99)]
    for n, v in vals:
        bw.write(n, v)
    for v in [0, 1, 17, 1 << 40, (1 << 64) - 1]:
        write_u64(bw, v)
    br = BitReader(bw.getvalue())
    assert [br.read(n) for n, _ in vals] == [v for _, v in vals]
    assert [read_u64(br) for _ in range(5)] == [0, 1, 17, 1 << 40, (1 << 64) - 1]


# ------------------------------------------------------------ decoding libjxl output
def test_decode_libjxl_files():
    names = sorted(f[:-5] for f in os.listdir(DATA) if f.endswith(".json"))
    assert names
    for name in names:
        ref = json.load(open(os.path.join(DATA, name + ".json")))
        img = mahi.decode(open(os.path.join(DATA, name + "_e7.jxl"), "rb").read())
        h, w, c = ref["shape"]
        assert (img.height, img.width, img.num_channels) == (h, w, c), name
        assert _pixels(img) == ref["pixels"], name


# ------------------------------------------------------------ encoder round trips
CASES = [
    (24, 17, 1, 0, 8, "smooth"),
    (33, 20, 3, 0, 8, "smooth"),
    (20, 20, 3, 1, 8, "noise"),
    (30, 18, 3, 0, 8, "blocks"),     # palette path
    (16, 16, 3, 0, 16, "smooth"),
    (19, 9, 1, 1, 10, "noise"),
    (300, 140, 1, 0, 8, "smooth"),   # 2 groups of 256x256
    (520, 40, 1, 0, 8, "blocks"),    # 3 groups, palette, multi-entry TOC
]


def _try_libjxl():
    try:
        import imagecodecs  # noqa: F401
        import numpy  # noqa: F401
        return imagecodecs.JPEGXL.available
    except Exception:
        return False


@pytest.mark.parametrize("case", CASES, ids=str)
def test_roundtrip(case):
    lib = _try_libjxl()
    for w, h, nc, alpha, bits, kind in [case]:
        img = _make_image(w, h, nc, alpha, bits, kind)
        for effort in (1, 2):
            data = mahi.encode(img, effort=effort, libjxl=False, mixing=False)
            out = mahi.decode(data)
            assert out.planes == img.planes, (w, h, nc, alpha, bits, kind, effort)
            if lib:
                import imagecodecs
                jxl = mahi.encode(img, effort=effort, jxl=True, libjxl=False)
                got = imagecodecs.jpegxl_decode(jxl).reshape(-1).tolist()
                assert got == _pixels(img), ("libjxl", w, h, nc, alpha, bits, kind, effort)


def test_roundtrip_effort3_small():
    img = _make_image(40, 30, 3, 1, 8, "smooth")
    assert mahi.decode(mahi.encode(img, effort=3, libjxl=False, mixing=False)).planes == img.planes


def test_png_io():
    img = _make_image(13, 7, 3, 1, 8, "noise")
    back = read_png(write_png(img))
    assert back.planes == img.planes and back.has_alpha
    img16 = _make_image(5, 4, 1, 0, 16, "noise")
    assert read_png(write_png(img16)).planes == img16.planes


def test_truncated_input_raises():
    data = mahi.encode(_make_image(20, 20, 3, 0, 8, "smooth"), libjxl=False, mixing=False)
    for cut in (1, 5, len(data) // 2, len(data) - 1):
        try:
            mahi.decode(data[:cut])
        except mahi.JxlError:
            pass
        else:
            raise AssertionError(f"decoding {cut} bytes did not fail")
