"""The context-mixing coder for graphics."""
import math
import os
import random
import sys
import zlib

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mahi  # noqa: E402
from mahi.__main__ import main  # noqa: E402
from mahi.encoder import encode_with_info  # noqa: E402
from mahi.imageio import write_image  # noqa: E402
from mahi.graphics import _Lanes, _minus, _plus, decode_colors, encode_colors  # noqa: E402
from mahi.mixing import GRAPHICS, GRAPHICS2, PHOTO, PHOTO1, worth_mixing, write_mixed  # noqa: E402
from mahi.photo import decode_planes, encode_planes  # noqa: E402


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
@pytest.mark.parametrize("method", [GRAPHICS, PHOTO])
def test_files_roundtrip(colored, alpha, grey, opaque, method):
    img = _image(23, 14, colored, alpha, grey, opaque)
    data = write_mixed(img, method=method)
    assert data[:2] == b"\xff\x4e" and data[2] >> 4 == method
    back = mahi.decode(data)
    assert back.planes == img.planes and (back.width, back.height) == (23, 14)
    assert (back.num_color_channels, back.has_alpha, back.bits_per_sample) == (colored, bool(alpha), 8)
    assert (back.alpha_plane() is not None) == bool(alpha)


@pytest.mark.parametrize("method", [GRAPHICS, PHOTO])
def test_damage_is_noticed(method):
    data = write_mixed(_image(23, 14, 3, 0), method=method)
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
    assert len(mahi.encode(img, libjxl=False)) == min(
        len(old), len(mahi.encode(img, mixing=True, libjxl=False)))
    assert write_mixed(img, below=50) is None and write_mixed(img, 50, PHOTO) is None
    assert mahi.encode(img, jxl=True, libjxl=False)[:2] == b"\xff\x0a"


def test_what_is_worth_trying():
    rnd = random.Random(3)
    noise = [[[rnd.randrange(256) for _ in range(120)] for _ in range(120)] for _ in range(3)]
    assert not worth_mixing(mahi.JxlImage(120, 120, noise, 8, 3, False))
    assert worth_mixing(_image(50, 50, 3, 1)) and worth_mixing(_image(120, 120, 3, 0))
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
    monkeypatch.setattr(encoder, "GRAPHICS_WIN", 1e9)
    assert mahi.encode(img, libjxl=False)[:2] == b"\xff\x4e" and set(efforts) == {1}
    monkeypatch.setattr(encoder, "GRAPHICS_WIN", 0)
    monkeypatch.setattr(encoder, "MIXING_WINS", 0)
    mahi.encode(img, libjxl=False)
    assert 2 in efforts


def test_files_of_the_test_version_are_refused():
    data = write_mixed(_image(9, 9, 3, 0))
    with pytest.raises(mahi.JxlError, match="test version"):
        mahi.decode(data[:2] + bytes([data[2] & 15]) + data[3:])


@pytest.mark.parametrize("channels,crc", [(1, 3392266296), (2, 2261648865), (3, 4288159385), (4, 2771714223)])
def test_files_of_the_earlier_graphics_coder(channels, crc):
    with open(os.path.join(os.path.dirname(__file__), "data", f"graphics2_{channels}.mahi"), "rb") as f:
        data = f.read()
    img = mahi.decode(data)
    assert data[2] >> 4 == GRAPHICS2 and (img.width, img.height, len(img.planes)) == (40, 24, channels)
    assert zlib.crc32(b"".join(bytes(row) for p in img.planes for row in p)) == crc
    with pytest.raises(mahi.JxlError):
        mahi.decode(data[:2] + bytes([data[2] + 16]) + data[3:])  # read by today's coder


@pytest.mark.parametrize("channels,crc", [(1, 3796532522), (2, 1690936772), (3, 1853538610), (4, 2863203831)])
def test_files_of_the_earlier_photo_coder(channels, crc, tmp_path, capsys):
    path = os.path.join(os.path.dirname(__file__), "data", f"photo1_{channels}.mahi")
    with open(path, "rb") as f:
        data = f.read()
    img = mahi.decode(data)
    assert data[2] >> 4 == PHOTO1 and (img.width, img.height, len(img.planes)) == (20, 12, channels)
    assert zlib.crc32(b"".join(bytes(row) for p in img.planes for row in p)) == crc
    # Only the order of the coded bits differs, so the size is the same up to a few bytes.
    new = write_mixed(img, method=PHOTO)
    assert new[2] >> 4 == PHOTO and mahi.decode(new).planes == img.planes and abs(len(new) - len(data)) < 4
    if channels > 1:
        with pytest.raises(mahi.JxlError):
            mahi.decode(data[:2] + new[2:3] + data[3:])  # read in the wrong order
    assert main(["info", path]) == 0 and "photos" in capsys.readouterr().out


def test_weights_learn_like_single_numbers():
    rnd = random.Random(6)
    lanes = _Lanes(9)
    numbers = [rnd.randint(-40000, 40000) for _ in range(9)]
    weights = [numbers, 0, lanes.pack(numbers)]
    for i in range(300):
        most = 22713 if i % 2 else 3
        x = [rnd.choice((-most, 0, most, rnd.randint(-most, most))) for _ in range(9)]
        rate = rnd.choice((-1, 1)) * rnd.randint(900, 65535) * rnd.randint(250, 1000)
        numbers = [w + ((v * rate + (1 << 24)) >> 25) for w, v in zip(numbers, x)]
        lanes.learn(weights, lanes.pack(x), rate)
        assert list(weights[0]) == numbers and weights[2] == lanes.pack(numbers)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_smooth_colors_roundtrip(channels):
    """Gradients fill the histograms, wrap around at 0 and 255, and make them halve."""
    rnd = random.Random(channels)
    colors = [sum(((x * (5 + c) + y * 3 + rnd.randint(0, 1)) & 255) << 8 * c for c in range(channels))
              for y in range(30) for x in range(50)]
    data = encode_colors(colors, 50, 30, channels)
    assert decode_colors(data, 50, 30, channels) == colors
    assert len(data) < 1500 * channels * 0.6


def test_byte_arithmetic():
    rnd = random.Random(5)
    for _ in range(200):
        a, b = [bytes(rnd.choice((0, 1, 127, 128, 255, rnd.randrange(256))) for _ in range(4)) for _ in "ab"]
        i, j = int.from_bytes(a, "big"), int.from_bytes(b, "big")
        assert _minus(i, j).to_bytes(4, "big") == bytes((p - q) & 255 for p, q in zip(a, b))
        assert _plus(i, j).to_bytes(4, "big") == bytes((p + q) & 255 for p, q in zip(a, b))


@pytest.mark.parametrize("w,h", [(1, 40), (40, 1), (3, 30), (64, 20)])
def test_stretches(w, h):
    """Repeated rows and tiles, that break at various places."""
    rnd = random.Random(w)
    row = [rnd.randrange(5) * 0x112233 for _ in range(w)]
    colors = [row[x] for y in range(h) for x in range(w)]
    for _ in range(6):
        colors[rnd.randrange(w * h)] = rnd.randrange(1 << 24)
    tiles = [row[(x % 8 + y % 5) % w] for y in range(h) for x in range(w)]
    for c in (colors, tiles, [7] * (w * h)):
        assert decode_colors(encode_colors(c, w, h, 3), w, h, 3) == c


@pytest.mark.parametrize("w,h", [(1, 1), (1, 9), (9, 1), (2, 5), (40, 3), (30, 25)])
def test_photo_sizes(w, h):
    rnd = random.Random(w)
    smooth = [[[min(255, max(0, 9 * x + 5 * y + 40 * c + rnd.randint(-9, 9))) for x in range(w)] for y in range(h)]
              for c in range(3)]
    noise = [[[rnd.choice((0, 255, rnd.randrange(256))) for _ in range(w)] for _ in range(h)] for _ in range(3)]
    for planes in (smooth, noise):
        for together in (True, False):
            assert decode_planes(encode_planes(planes, together=together), w, h, 3, together) == planes


def test_photos_are_coded_as_photos(tmp_path, capsys):
    rnd = random.Random(1)
    grain = [[rnd.gauss(0, 6) for _ in range(64)] for _ in range(64)]  # as in photos, mostly the same in all channels
    planes = [[[int(110 + 40 * math.sin(x / 9 + c) + 30 * math.cos(y / 7) + grain[y][x] + rnd.gauss(0, 1))
                for x in range(64)] for y in range(64)] for c in range(3)]
    img = mahi.JxlImage(64, 64, planes, 8, 3, False)
    data, how = encode_with_info(img, libjxl=False)
    assert how == "photo" and mahi.decode(data).planes == planes
    assert len(data) < len(mahi.encode(img, libjxl=False, mixing=False))
    (tmp_path / "a.mahi").write_bytes(data)
    assert main(["info", str(tmp_path / "a.mahi")]) == 0 and "photos" in capsys.readouterr().out
