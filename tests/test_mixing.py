"""The context-mixing coder for graphics."""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mahi  # noqa: E402
from mahi.__main__ import main  # noqa: E402
from mahi.imageio import write_image  # noqa: E402
from mahi.mixing import decode_colors, encode_colors, worth_mixing, write_mixed  # noqa: E402


def _picture(w, h, channels, seed=1):
    """Flat areas, a repeated pattern and some noise."""
    rnd = random.Random(seed)
    top = (1 << 8 * channels) - 1
    few = [rnd.randint(0, top) for _ in range(5)]
    return [rnd.randint(0, top) if rnd.random() < 0.03 else few[(x // 5 + y // 4) % 5 if x > w // 2 else 0]
            for y in range(h) for x in range(w)]


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
@pytest.mark.parametrize("w,h", [(1, 1), (1, 9), (9, 1), (2, 2), (31, 17)])
def test_colors_roundtrip(w, h, channels):
    colors = _picture(w, h, channels)
    assert decode_colors(encode_colors(colors, w, h, channels), w, h, channels) == colors


def test_flat_image_is_tiny():
    assert len(encode_colors([0x336699] * 4000, 80, 50, 3)) < 20


def _image(w, h, colored, alpha, grey=False, opaque=False):
    n = colored + alpha
    v = _picture(w, h, n)
    planes = [[[v[y * w + x] >> 8 * c & 255 for x in range(w)] for y in range(h)] for c in range(n)]
    if grey:
        planes[:3] = [planes[0]] * 3
    if opaque:
        planes[-1] = [[255] * w for _ in range(h)]
    return mahi.JxlImage(w, h, planes, 8, colored, bool(alpha))


@pytest.mark.parametrize("colored,alpha,grey,opaque", [
    (1, 0, False, False), (3, 0, False, False), (3, 0, True, False), (1, 1, False, False),
    (3, 1, False, False), (3, 1, False, True), (3, 1, True, True), (1, 1, False, True)])
def test_files_roundtrip(colored, alpha, grey, opaque):
    img = _image(23, 14, colored, alpha, grey, opaque)
    data = mahi.encode(img, mixing=True, libjxl=False)
    assert data[:2] == b"\xff\x4e"
    back = mahi.decode(data)
    assert back.planes == img.planes and (back.width, back.height) == (23, 14)
    assert (back.num_color_channels, back.has_alpha, back.bits_per_sample) == (colored, bool(alpha), 8)
    assert (back.alpha_plane() is not None) == bool(alpha)


def test_damage_is_noticed():
    data = mahi.encode(_image(23, 14, 3, 0), mixing=True, libjxl=False)
    bad = [data[:n] for n in range(2, len(data), 7)] + [data + b"\0", data[:-4] + b"\0" + data[-4:]]
    for i in range(2, len(data), 5):
        if i not in (3, 4):  # another size is also noticed, but slowly
            bad.append(data[:i] + bytes([data[i] ^ 16]) + data[i + 1:])
    bad.append(data[:3] + b"\xff\xff\xff\x7f\xff\xff\xff\x7f" + data[5:])  # huge
    for b in bad:
        with pytest.raises(mahi.JxlError):
            mahi.decode(b)


def test_encoder_keeps_the_smaller_file(monkeypatch):
    img = _image(60, 40, 3, 0)
    old = mahi.encode(img, mixing=False, libjxl=False)
    assert old[:2] == b"\xff\x4d"
    assert len(mahi.encode(img, libjxl=False)) == min(len(old), len(write_mixed(img)))
    assert write_mixed(img, below=50) is None
    assert mahi.encode(img, jxl=True, libjxl=False)[:2] == b"\xff\x0a"


def test_what_is_worth_trying():
    rnd = random.Random(3)
    noise = [[[rnd.randrange(256) for _ in range(50)] for _ in range(50)] for _ in range(3)]
    assert not worth_mixing(mahi.JxlImage(50, 50, noise, 8, 3, False))
    assert worth_mixing(_image(50, 50, 3, 1))
    deep = mahi.JxlImage(2, 1, [[[0, 1000]]], 16, 1, False)
    assert not worth_mixing(deep)
    with pytest.raises(ValueError):
        mahi.encode(deep, mixing=True)


def test_cli(tmp_path, capsys):
    write_image(str(tmp_path / "a.png"), _image(60, 40, 3, 0))
    a, m, b = (str(tmp_path / n) for n in ("a.png", "a.mahi", "b.png"))
    assert main(["encode", a, m, "--no-libjxl"]) == 0
    assert "context mixing" in capsys.readouterr().out
    assert main(["info", m]) == 0 and "context mixing" in capsys.readouterr().out
    assert main(["decode", m, b]) == 0
    assert mahi.decode(open(m, "rb").read()).planes == _image(60, 40, 3, 0).planes


def test_a_clear_win_skips_the_search(monkeypatch):
    """The full search only runs if the quick look is close to context mixing."""
    from mahi import encoder
    img = _image(60, 40, 3, 0)
    efforts = []
    real = encoder.FramePlan.__init__

    def init(self, channels, nb_meta, transforms, dim, effort, *args, **kw):
        efforts.append(effort)
        real(self, channels, nb_meta, transforms, dim, effort, *args, **kw)
    monkeypatch.setattr(encoder.FramePlan, "__init__", init)
    monkeypatch.setattr(encoder, "MIXING_WINS", 1e9)
    assert mahi.encode(img, libjxl=False)[:2] == b"\xff\x4e" and set(efforts) == {1}
    monkeypatch.setattr(encoder, "MIXING_WINS", 1e-9)
    mahi.encode(img, libjxl=False)
    assert 2 in efforts
