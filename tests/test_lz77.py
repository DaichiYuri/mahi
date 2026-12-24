"""LZ77: the choice of copies against brute force, and streams read back."""

import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mahi import lz77
from mahi.bitstream import BitReader, BitWriter
from mahi.entropy import SymbolReader, decode_histograms
from mahi.entropy_encode import EntropyEncoder


def test_choice_is_close_to_brute_force():
    rng = np.random.default_rng(0)
    used, ours, ideal = 0, 0.0, 0.0
    for _ in range(250):
        n, width = int(rng.integers(5, 60)), int(rng.integers(3, 9))
        val, cost = rng.integers(0, 3, n), rng.uniform(0, 6, n)
        runs = lz77.find_runs(val, cost, width)
        if not len(runs):
            continue

        def price(length, dist):
            return 3.0 + dist * 0.05

        start, length, dist = lz77.choose(val, cost, width, runs, price)
        P = np.concatenate(([0.0], np.cumsum(cost)))
        total, end = P[-1], 0
        for a, k, d in zip(start, length, dist):
            assert a >= end and k >= lz77.MIN_LENGTH and d <= a
            assert all(val[a + i] == val[a + i - d] for i in range(k))
            end = a + k
            total += price(k, lz77.distance_values(np.array([d]), width)[0]) - (P[end] - P[a])
            used += 1
        best = [0.0]
        prices = price(0, lz77.distance_values(runs[2], width))
        for i in range(1, n + 1):
            options = [best[-1] + cost[i - 1]]
            for a, b, p in zip(runs[0], runs[1], prices):
                options += [best[s] + p for s in range(a, i - lz77.MIN_LENGTH + 1) if i <= b]
            best.append(min(options))
        # The minimum length can make a later start better, which is not searched for.
        assert best[-1] - 1e-6 <= total <= best[-1] * 1.1
        ours, ideal = ours + total, ideal + best[-1]
    assert used > 100 and ours < 1.01 * ideal


@pytest.mark.parametrize("ans", [True, False])
def test_streams_with_copies_read_back(ans):
    rnd = random.Random(5)
    words = [[rnd.choice([0, 1, 5, 300, 70000]) for _ in range(rnd.randint(4, 40))] for _ in range(12)]
    streams, widths = [], [0, 17, 64]
    for k in range(3):
        val = np.array(sum((rnd.choice(words) for _ in range(150)), []), dtype=np.int64)
        streams.append((np.arange(len(val)) // 7 % 5, val))
    plain = EntropyEncoder(5, streams)
    coder = plain.with_copies(widths)
    assert coder.lz77 and coder.bits < 0.6 * plain.bits
    if coder.use_ans != ans:  # force the other kind of code
        copies = [(c, v, m) for c, v, m in coder.streams]
        old = EntropyEncoder._plan
        try:
            EntropyEncoder._plan = staticmethod(
                lambda p, l, a: old(p, l, a) if a == ans else (float("inf"),) + old(p, l, a)[1:])
            coder = EntropyEncoder(6, copies, lz77=True)
        finally:
            EntropyEncoder._plan = staticmethod(old)
        assert coder.use_ans == ans
    for i, (ctx, val) in enumerate(streams):
        bw = BitWriter()
        coder.write_header(bw)
        coder.write_stream(bw, i)
        br = BitReader(bw.getvalue() + bytes(8))
        reader = SymbolReader(decode_histograms(br, 5), br, widths[i])
        assert [reader.read(c) for c in ctx.tolist()] == val.tolist()
        assert not ans or reader.check_final_state()
