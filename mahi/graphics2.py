"""Reads graphics of an earlier version of mahi: files FF 4E with method 2.

They differ from today's (graphics.py) in the contexts for candidates and for the
channels of new colours. There, no histograms were used.
"""

from __future__ import annotations

from . import graphics
from .graphics import ASK, FIRST, M64, SECOND, _between, _clip, _distance, _hash, _mix, _Model, _small

START = (
    (10600, 10000, 18500, 26000, 14500, 12400, 17300, 13800, 15300, 17200),
    (10000, 13100, 18600, 11600, 9200, 14100, 13100, 11300),
    (22900, 15800, 24300, 19000),
    (6400, 9100, 16700, 14500, 12900, 12400, 13000, 13400, 12100, 7500, 8100, 13000, 11800, 9500, 11000),
    (11500, 15200, 10100, 12400, 12000, 10200, 7400, 10200, 12600, 9500),
    (4300, 18500, 12800, 14600, 8800, 8600, 9400, 13300, 11900, 10100, 11500, 13400, 11400, 12700, 15200,
     13100, 11000),
)


def decode_colors(data: bytes, w: int, h: int, channels: int) -> list[int]:
    return graphics.decode_colors(data, w, h, channels, _OldModel, START)


class _OldModel(_Model):

    def _surroundings(self, near, r, run, best: int, pattern: int, x: int, recent: int):
        W, N, NW, NE, WW = near[:5]
        return (
            _mix(101, W), _mix(102, N), _hash(105, W, N, NW, NE), _mix(109, pattern), _hash(111, W, WW, N),
            _hash(114, r[0] & M64, run[0]), _hash(116, r[best] & M64, W, N), _mix(117, x),
            _hash(119, run[1], recent))

    def _ask(self, c: int, v: int, surroundings, i: int, which: int, set2: int) -> int:
        return self.code(c == v, [_mix(k, which) for k in surroundings], ASK, which, set2)

    def _new_color(self, v, near, r, x: int, wrong: list[int]) -> int:
        """Code a colour that is none of ``wrong``, one channel after the other."""
        code = self.code
        W, N, NW, NE, WW, NN, NEE, _, NNE, _ = near[:10]
        got = mask = first = off = before = 0
        for o, channel in enumerate(self.order):
            sh = 8 * channel
            if o:
                known = self._known_color(v, o, got, mask, near, r, wrong)
                if known >= 0:
                    return known
            w, n, nw, ne, ww, nn = [c >> sh & 255 for c in near[:6]]
            gradient = _clip(w + n - nw)
            moved, up, left = _clip(gradient + off), _clip(2 * n - nn + off), _clip(2 * w - ww + off)
            # Contexts: exact ones, that the bits so far are added to; does a guess fit so far,
            # and which bit does it expect; how far a guess is from the middle of what is left.
            if not o:
                exact = [
                    _mix(7008, 0), _mix(7007, gradient >> 2), _hash(7011, W, WW), _hash(7020, N, NN),
                    _hash(7023, NE, NEE), _mix(7021, sum((c >> sh & 255) >> 6 << 2 * i for i, c in enumerate(near[:10]))),
                    _mix(7022, (w - nw + 256) >> 4 | (n - nw + 256) >> 4 << 6 | (ne - n + 256) >> 4 << 12 | w >> 5 << 18),
                    _mix(7025, w >> 2 | n >> 2 << 6 | ne >> 2 << 12 | nw >> 2 << 18),
                    _mix(7027, n >> 4 | nn >> 4 << 4 | w >> 4 << 8 | ww >> 4 << 12), _mix(7031, x)]
                fits = ((8009, up), (8010, left))
                fars = ((8206, _clip(n + ne - (NNE >> sh & 255))),)
                chosen = ne, gradient
            else:
                seen = _mix(o + 1, got)
                v0 = got >> first & 255
                fw, fn, fe, fww = [c >> first & 255 for c in (W, N, NE, WW)]
                edge = _between(fw, fe, w, ne, v0)
                exact = [
                    _mix(7008, o), _mix(7001, seen), _hash(7007, o, moved >> 2, before >> 3),
                    _hash(7015, seen, r[0] & M64, r[1] & M64), _hash(9018, o, (3 * w + 3 * n - 2 * nw + ne + 512) >> 4),
                    _hash(9022, o, up), _hash(9023, o, left), _hash(7003, seen, N),
                    _hash(7024, seen, w >> 5 | n >> 5 << 3 | nw >> 5 << 6 | ne >> 5 << 9 | ww >> 5 << 12 | nn >> 5 << 15)]
                fits = ((8003, moved), (8004, before), (8005, edge))
                fars = ((8200, _between(fw, fn, w, n, v0)), (8201, edge), (8202, _between(fn, fww, n, ww, v0)))
                chosen = moved, edge
            guesses = w, n, gradient, moved
            right = [1, 1, 1, 1]  # which guesses, fits and chosen ones agree with all bits so far
            fit = [1] * len(fits)
            picked = [1, 1]
            node = 1
            for b in range(7, -1, -1):
                place = o * 8 + b
                summary = 0
                for i in 0, 1, 2, 3:
                    if right[i]:
                        summary |= (1 + (guesses[i] >> b & 1)) << 2 * i
                middle = (node << (b + 1) & 255) + (1 << b)
                contexts = [_mix(k, node) for k in exact]
                contexts.append(_small(8100, place, summary))
                for i, (k, e) in enumerate(fits):
                    contexts.append(_small(k, place, fit[i] * 2 + (e >> b & 1)))
                for k, e in fars:
                    contexts.append(_small(k, place, _distance(e - middle)))
                bit = code(None if v is None else v >> (sh + b) & 1, contexts, SECOND if o else FIRST, 32 + place,
                           640 + place * 16 + (right[0] | right[1] << 1 | picked[0] << 2 | picked[1] << 3))
                for i in 0, 1, 2, 3:
                    if guesses[i] >> b & 1 != bit:
                        right[i] = 0
                for i, (k, e) in enumerate(fits):
                    if e >> b & 1 != bit:
                        fit[i] = 0
                for i in 0, 1:
                    if chosen[i] >> b & 1 != bit:
                        picked[i] = 0
                node = node * 2 + bit
            before = node & 255
            got |= before << sh
            mask |= 255 << sh
            off = before - gradient
            if not o:
                first = sh
        return got
