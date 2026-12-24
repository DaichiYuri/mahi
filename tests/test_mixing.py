"""The context-mixing coder for graphics."""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mahi.mixing import decode_colors, encode_colors  # noqa: E402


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
