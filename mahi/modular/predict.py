"""Predictors, the weighted predictor and MA-tree properties.

Ports lib/jxl/modular/encoding/context_predict.h.

Modular mode codes each sample as ``value = residual * multiplier + offset
+ prediction``. The prediction comes from one of 14 predictors using the
already decoded neighbours::

        NN
    NW  N  NE NEE
 WW  W  [x]

When an edge neighbour does not exist it is replaced by a nearby one
(see :func:`neighbors`). The *weighted predictor* (WP) mixes four simple
sub-predictors, weighting each by how well it did on nearby pixels.
"""

from __future__ import annotations

# Predictor ids (enum Predictor in modular/options.h)
ZERO, LEFT, TOP, AVERAGE0, SELECT, GRADIENT, WEIGHTED, TOP_RIGHT, TOP_LEFT, \
    LEFT_LEFT, AVERAGE1, AVERAGE2, AVERAGE3, AVERAGE4 = range(14)
NUM_PREDICTORS = 14
PREDICTOR_NAMES = ["Zero", "Left", "Top", "Average0", "Select", "Gradient", "Weighted",
                   "TopRight", "TopLeft", "LeftLeft", "Average1", "Average2", "Average3",
                   "Average4"]

# Property layout used by MA trees:
#   0 channel index, 1 stream (group) id, 2 y, 3 x, 4 |N|, 5 |W|, 6 N, 7 W,
#   8 W - (W+N-NW of the previous pixel), 9 W+N-NW, 10 W-NW, 11 NW-N,
#   12 N-NE, 13 N-NN, 14 W-WW, 15 WP max error,
#   16.. four properties per previous channel of the same size ("references")
NUM_STATIC_PROPERTIES = 2
NUM_NONREF_PROPERTIES = 16
WP_PROPERTY = 15
EXTRA_PROPS_PER_CHANNEL = 4

PRED_EXTRA_BITS = 3
PREDICTION_ROUND = ((1 << PRED_EXTRA_BITS) >> 1) - 1

_DIVLOOKUP = [
    16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152,
    1864135, 1677721, 1525201, 1398101, 1290555, 1198372, 1118481, 1048576,
    986895, 932067, 883011, 838860, 798915, 762600, 729444, 699050,
    671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288,
    508400, 493447, 479349, 466033, 453438, 441505, 430185, 419430,
    409200, 399457, 390167, 381300, 372827, 364722, 356962, 349525,
    342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593,
    294337, 289262, 284359, 279620, 275036, 270600, 266305, 262144]


def tdiv(a: int, b: int) -> int:
    """C-style integer division (truncates toward zero; b > 0)."""
    return a // b if a >= 0 else -((-a) // b)


def clamped_gradient(n: int, w: int, l: int) -> int:
    """N + W - NW, clamped to the range [min(N, W), max(N, W)]."""
    m = n if n < w else w
    M = w if n < w else n
    if l > M:
        return m
    if l < m:
        return M
    return n + w - l


def predict_one(p: int, left: int, top: int, toptop: int, topleft: int, topright: int,
                leftleft: int, toprightright: int, wp_pred: int) -> int:
    """Evaluate predictor ``p`` (detail::PredictOne)."""
    if p == GRADIENT:
        return clamped_gradient(left, top, topleft)
    if p == ZERO:
        return 0
    if p == LEFT:
        return left
    if p == TOP:
        return top
    if p == WEIGHTED:
        return wp_pred
    if p == SELECT:
        q = left + top - topleft
        return left if abs(q - left) < abs(q - top) else top
    if p == AVERAGE0:
        return tdiv(left + top, 2)
    if p == TOP_RIGHT:
        return topright
    if p == TOP_LEFT:
        return topleft
    if p == LEFT_LEFT:
        return leftleft
    if p == AVERAGE1:
        return tdiv(left + topleft, 2)
    if p == AVERAGE2:
        return tdiv(topleft + top, 2)
    if p == AVERAGE3:
        return tdiv(top + topright, 2)
    if p == AVERAGE4:
        return tdiv(6 * top - 2 * toptop + 7 * left + leftleft + toprightright + 3 * topright + 8, 16)
    return 0


def neighbors(row, prev, prev2, x: int, y: int, w: int):
    """Return (W, N, NW, NE, WW, NN, NEE) with libjxl's edge rules.

    ``row`` is the current row, ``prev``/``prev2`` the two rows above (or
    None). Missing neighbours fall back to W (then N), so the first pixel of
    the image predicts 0.
    """
    if x:
        W = row[x - 1]
    elif y:
        W = prev[x]
    else:
        W = 0
    if y:
        N = prev[x]
        NW = prev[x - 1] if x else W
        NE = prev[x + 1] if x + 1 < w else N
        NEE = prev[x + 2] if x + 2 < w else NE
        NN = prev2[x] if y > 1 else N
    else:
        N = NW = W
        NE = NEE = N
        NN = N
    WW = row[x - 2] if x > 1 else W
    return W, N, NW, NE, WW, NN, NEE


# Parameter sets of the weighted predictor: the default, then those libjxl tries.
WP_MODES = (
    (16, 10, 7, 7, 7, 0, 0, (13, 12, 12, 12)),
    (8, 8, 4, 0, 3, 23, 2, (13, 12, 12, 11)),
    (10, 9, 7, 0, 0, 16, 9, (13, 12, 13, 12)),
    (16, 8, 0, 16, 0, 23, 0, (13, 13, 12, 12)),
    (10, 10, 5, 5, 5, 12, 4, (13, 12, 12, 12)),
)


class WeightedHeader:
    """Parameters of the weighted predictor (weighted::Header)."""

    __slots__ = ("p1C", "p2C", "p3Ca", "p3Cb", "p3Cc", "p3Cd", "p3Ce", "w")

    def __init__(self, mode: int = 0):
        """Default parameters, or one of libjxl's other presets (``WP_MODES``)."""
        *p, w = WP_MODES[mode]
        self.p1C, self.p2C, self.p3Ca, self.p3Cb, self.p3Cc, self.p3Cd, self.p3Ce = p
        self.w = list(w)

    @staticmethod
    def read(br) -> "WeightedHeader":
        h = WeightedHeader()
        if br.read_bool():  # all_default
            return h
        h.p1C, h.p2C = br.read(5), br.read(5)
        h.p3Ca, h.p3Cb, h.p3Cc, h.p3Cd, h.p3Ce = (br.read(5) for _ in range(5))
        h.w = [br.read(4) for _ in range(4)]
        return h

    def write(self, bw) -> None:
        p = [self.p1C, self.p2C, self.p3Ca, self.p3Cb, self.p3Cc, self.p3Cd, self.p3Ce]
        default = (*p, self.w) == (*WP_MODES[0][:-1], list(WP_MODES[0][-1]))
        bw.write_bool(default)
        if not default:
            for v in p:
                bw.write(5, v)
            for v in self.w:
                bw.write(4, v)


class WeightedPredictor:
    """State of the weighted (self-correcting) predictor for one channel.

    It keeps, for two rows, each sub-predictor's absolute error and the
    final prediction's signed error. ``predict`` mixes the four
    sub-predictions with weights from nearby errors; ``update`` records
    the errors once the true value is known. Values carry 3 extra bits of
    precision internally (``PRED_EXTRA_BITS``).
    """

    __slots__ = ("hdr", "w", "pred_errors", "error", "prediction", "pred", "wrap")

    def __init__(self, hdr: WeightedHeader, xsize: int, wrap: bool = False):
        self.hdr = hdr
        self.w = xsize
        # libjxl stores errors as uint32/int32; only matters for >24-bit data.
        self.wrap = wrap
        size = (xsize + 2) * 2
        self.pred_errors = [[0] * size for _ in range(4)]
        self.error = [0] * size
        self.prediction = [0, 0, 0, 0]
        self.pred = 0

    def predict(self, x: int, y: int, N: int, W: int, NE: int, NW: int, NN: int) -> tuple[int, int]:
        """Return ``(prediction, max_error_property)`` (State::Predict)."""
        xsize = self.w
        if y & 1:
            cur_row, prev_row = 0, xsize + 2
        else:
            cur_row, prev_row = xsize + 2, 0
        pos_N = prev_row + x
        pos_NE = pos_N + 1 if x < xsize - 1 else pos_N
        pos_NW = pos_N - 1 if x > 0 else pos_N
        hdr = self.hdr
        pe = self.pred_errors
        weights = [0, 0, 0, 0]
        for i in range(4):
            e = pe[i][pos_N] + pe[i][pos_NE] + pe[i][pos_NW]
            if self.wrap:
                e &= 0xFFFFFFFF
            shift = (e + 1).bit_length() - 1 - 5
            if shift < 0:
                shift = 0
            weights[i] = 4 + ((hdr.w[i] * _DIVLOOKUP[e >> shift]) >> shift)
        N <<= 3
        W <<= 3
        NE <<= 3
        NW <<= 3
        NN <<= 3
        err = self.error
        teW = err[cur_row + x - 1] if x else 0
        teN = err[pos_N]
        teNW = err[pos_NW]
        teNE = err[pos_NE]
        sumWN = teN + teW
        # Property 15: the neighbouring error with the largest magnitude.
        p = teW
        if abs(teN) > abs(p):
            p = teN
        if abs(teNW) > abs(p):
            p = teNW
        if abs(teNE) > abs(p):
            p = teNE
        pr = self.prediction
        pr[0] = W + NE - N
        pr[1] = N - (((sumWN + teNE) * hdr.p1C) >> 5)
        pr[2] = W - (((sumWN + teNW) * hdr.p2C) >> 5)
        pr[3] = N - ((teNW * hdr.p3Ca + teN * hdr.p3Cb + teNE * hdr.p3Cc
                      + (NN - N) * hdr.p3Cd + (NW - W) * hdr.p3Ce) >> 5)
        # Weighted average of the four sub-predictions.
        wsum = weights[0] + weights[1] + weights[2] + weights[3]
        log_weight = wsum.bit_length() - 1
        sh = log_weight - 4
        w0, w1, w2, w3 = weights[0] >> sh, weights[1] >> sh, weights[2] >> sh, weights[3] >> sh
        wsum = w0 + w1 + w2 + w3
        s = (wsum >> 1) - 1 + pr[0] * w0 + pr[1] * w1 + pr[2] * w2 + pr[3] * w3
        pred = (s * _DIVLOOKUP[wsum - 1]) >> 24
        # If the neighbouring errors disagree in sign, don't clamp.
        if ((teN ^ teW) | (teN ^ teNW)) <= 0:
            mx = max(W, NE, N)
            mn = min(W, NE, N)
            pred = mn if pred < mn else (mx if pred > mx else pred)
        self.pred = pred
        return (pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, p

    def update(self, val: int, x: int, y: int) -> None:
        """Record errors after the true sample is known (State::UpdateErrors)."""
        xsize = self.w
        if y & 1:
            cur_row, prev_row = 0, xsize + 2
        else:
            cur_row, prev_row = xsize + 2, 0
        val <<= 3
        pr = self.prediction
        if self.wrap:
            self.error[cur_row + x] = ((self.pred - val + 0x80000000) & 0xFFFFFFFF) - 0x80000000
            for i in range(4):
                e = ((abs(pr[i] - val) + PREDICTION_ROUND) >> PRED_EXTRA_BITS) & 0xFFFFFFFF
                pe = self.pred_errors[i]
                pe[cur_row + x] = e
                pe[prev_row + x + 1] = (pe[prev_row + x + 1] + e) & 0xFFFFFFFF
            return
        self.error[cur_row + x] = self.pred - val
        for i in range(4):
            e = (abs(pr[i] - val) + PREDICTION_ROUND) >> PRED_EXTRA_BITS
            pe = self.pred_errors[i]
            pe[cur_row + x] = e
            pe[prev_row + x + 1] += e


def reference_properties(channels, ci: int, y: int, num_ref_channels: int, w: int):
    """Per-pixel 'reference' properties from earlier channels (PrecomputeReferences).

    For up to ``num_ref_channels`` previous channels with the same shape as
    channel ``ci`` (nearest first), each pixel gets four properties:
    |v|, v, |v - gradient prediction|, v - gradient prediction.
    Returns one list per x.
    """
    out = [[0] * (num_ref_channels * EXTRA_PROPS_PER_CHANNEL) for _ in range(w)]
    target = channels[ci]
    offset = 0
    j = ci - 1
    while j >= 0 and offset < num_ref_channels * EXTRA_PROPS_PER_CHANNEL:
        ch = channels[j]
        j -= 1
        if not ch.same_shape(target):
            continue
        rpp = ch.rows[y]
        rprev = ch.rows[y - 1] if y else rpp
        for x in range(w):
            v = rpp[x]
            vleft = rpp[x - 1] if x else 0
            vtop = rprev[x] if y else vleft
            vtopleft = rprev[x - 1] if (x and y) else vleft
            d = v - clamped_gradient(vleft, vtop, vtopleft)
            o = out[x]
            o[offset] = abs(v)
            o[offset + 1] = v
            o[offset + 2] = abs(d)
            o[offset + 3] = d
        offset += EXTRA_PROPS_PER_CHANNEL
    return out
