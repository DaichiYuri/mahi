"""Modular transforms: RCT, Palette, Squeeze, and the .mahi shape layer.

Ports lib/jxl/modular/transform/{transform,rct,palette,squeeze}.cc and the
forward versions the encoder needs (enc_rct.cc, enc_palette.cc).

Each transform has:

* ``meta_apply(image)``: change the channel *list* the way the encoder's
  forward transform did, so the decoder knows the sizes of the channels it
  is about to decode (MetaApply);
* ``inverse(image, wp_header)``: rebuild the original channels after
  decoding (Inverse).
"""

from __future__ import annotations

from ..bitstream import BitReader, BitWriter, JxlError
from ..fields import Val, Bits, BitsOffset, read_u32, write_u32
from ..shapes import ShapeLayer
from .image import Channel, ModularImage
from .predict import (WeightedPredictor, neighbors, predict_one, tdiv, ZERO, WEIGHTED)

RCT, PALETTE, SQUEEZE = 0, 1, 2
SHAPES = 3  # invalid in JPEG XL, used by .mahi: subtract a painted shape layer

_BEGIN_C_DIST = (Bits(3), BitsOffset(6, 8), BitsOffset(10, 72), BitsOffset(13, 1096))


class SqueezeParams:
    __slots__ = ("horizontal", "in_place", "begin_c", "num_c")

    def __init__(self, horizontal=False, in_place=False, begin_c=0, num_c=2):
        self.horizontal = horizontal
        self.in_place = in_place
        self.begin_c = begin_c
        self.num_c = num_c


class Transform:
    """One transform step, as stored in a modular GroupHeader."""

    def __init__(self, tid: int, begin_c: int = 0, rct_type: int = 6, num_c: int = 3,
                 nb_colors: int = 256, nb_deltas: int = 0, predictor: int = ZERO,
                 squeezes: list[SqueezeParams] | None = None,
                 layer: ShapeLayer | None = None):
        self.layer = layer
        self.id = tid
        self.begin_c = begin_c
        self.rct_type = rct_type
        self.num_c = num_c
        self.nb_colors = nb_colors
        self.nb_deltas = nb_deltas
        self.predictor = predictor
        self.squeezes = squeezes if squeezes is not None else []

    # ------------------------------------------------------------ fields
    @staticmethod
    def read(br: BitReader) -> "Transform":
        tid = read_u32(br, Val(RCT), Val(PALETTE), Val(SQUEEZE), Val(SHAPES))
        t = Transform(tid)
        if tid == SHAPES:
            t.layer = ShapeLayer.read(br)
        if tid in (RCT, PALETTE):
            t.begin_c = read_u32(br, *_BEGIN_C_DIST)
        if tid == RCT:
            t.rct_type = read_u32(br, Val(6), Bits(2), BitsOffset(4, 2), BitsOffset(6, 10))
            if t.rct_type >= 42:
                raise JxlError("invalid RCT type")
        if tid == PALETTE:
            t.num_c = read_u32(br, Val(1), Val(3), Val(4), BitsOffset(13, 1))
            t.nb_colors = read_u32(br, BitsOffset(8, 0), BitsOffset(10, 256),
                                   BitsOffset(12, 1280), BitsOffset(16, 5376))
            t.nb_deltas = read_u32(br, Val(0), BitsOffset(8, 1), BitsOffset(10, 257),
                                   BitsOffset(16, 1281))
            t.predictor = br.read(4)
            if t.predictor >= 14:
                raise JxlError("invalid palette predictor")
        if tid == SQUEEZE:
            n = read_u32(br, Val(0), BitsOffset(4, 1), BitsOffset(6, 9), BitsOffset(8, 41))
            for _ in range(n):
                p = SqueezeParams()
                p.horizontal = br.read_bool()
                p.in_place = br.read_bool()
                p.begin_c = read_u32(br, *_BEGIN_C_DIST)
                p.num_c = read_u32(br, Val(1), Val(2), Val(3), BitsOffset(4, 4))
                t.squeezes.append(p)
        return t

    def write(self, bw: BitWriter) -> None:
        write_u32(bw, self.id, Val(RCT), Val(PALETTE), Val(SQUEEZE), Val(SHAPES))
        if self.id in (RCT, PALETTE):
            write_u32(bw, self.begin_c, *_BEGIN_C_DIST)
        if self.id == RCT:
            write_u32(bw, self.rct_type, Val(6), Bits(2), BitsOffset(4, 2), BitsOffset(6, 10))
        elif self.id == PALETTE:
            write_u32(bw, self.num_c, Val(1), Val(3), Val(4), BitsOffset(13, 1))
            write_u32(bw, self.nb_colors, BitsOffset(8, 0), BitsOffset(10, 256),
                      BitsOffset(12, 1280), BitsOffset(16, 5376))
            write_u32(bw, self.nb_deltas, Val(0), BitsOffset(8, 1), BitsOffset(10, 257),
                      BitsOffset(16, 1281))
            bw.write(4, self.predictor)
        elif self.id == SHAPES:
            self.layer.write(bw)
        else:
            raise NotImplementedError("the encoder does not emit squeeze")

    # ------------------------------------------------------------ dispatch
    def meta_apply(self, image: ModularImage) -> None:
        if self.id == RCT:
            _check_equal_channels(image, self.begin_c, self.begin_c + 2)
        elif self.id == PALETTE:
            _meta_palette(image, self.begin_c, self.begin_c + self.num_c - 1,
                          self.nb_colors, self.nb_deltas)
        elif self.id == SHAPES:
            shape_channel(image)
        else:
            _meta_squeeze(image, self.squeezes)

    def inverse(self, image: ModularImage, wp_header) -> None:
        if self.id == RCT:
            inverse_rct(image, self.begin_c, self.rct_type)
        elif self.id == PALETTE:
            inverse_palette(image, self.begin_c, self.nb_colors, self.nb_deltas,
                            self.predictor, wp_header)
        elif self.id == SHAPES:
            self.layer.add_to(shape_channel(image).rows)
        else:
            inverse_squeeze(image, self.squeezes)


def _check_equal_channels(image: ModularImage, c1: int, c2: int) -> None:
    if c1 > len(image.channels) or c2 >= len(image.channels) or c2 < c1:
        raise JxlError("transform channel range out of bounds")
    if c1 < image.nb_meta_channels <= c2:
        raise JxlError("transform mixes meta and non-meta channels")
    for c in range(c1 + 1, c2 + 1):
        if not image.channels[c].same_shape(image.channels[c1]):
            raise JxlError("transform channels have different shapes")


# ===================================================================== Shapes
def shape_channel(image: ModularImage) -> Channel:
    """The channel a shape layer applies to: the only non-meta channel."""
    if len(image.channels) != image.nb_meta_channels + 1:
        raise JxlError("a shape layer needs exactly one pixel channel")
    return image.channels[-1]


# ===================================================================== RCT
def _rct_permutation(permutation: int) -> tuple[int, int, int]:
    """Output channel slot for each of the 3 RCT inputs."""
    return (permutation % 3,
            (permutation + 1 + permutation // 3) % 3,
            (permutation + 2 - permutation // 3) % 3)


def inverse_rct(image: ModularImage, begin_c: int, rct_type: int) -> None:
    """Undo a reversible colour transform (InvRCT).

    ``rct_type = 7 * permutation + kind``. kind 0 only permutes, kinds 1-5
    add the first channel to the others in various ways, and kind 6 is
    YCoCg-R. The permutation then reorders the three outputs.
    """
    _check_equal_channels(image, begin_c, begin_c + 2)
    if rct_type == 0:
        return
    permutation, kind = divmod(rct_type, 7)
    m = begin_c
    c0, c1, c2 = image.channels[m], image.channels[m + 1], image.channels[m + 2]
    p0, p1, p2 = _rct_permutation(permutation)
    if kind == 0:
        image.channels[m + p0], image.channels[m + p1], image.channels[m + p2] = c0, c1, c2
        return
    second, third = kind >> 1, kind & 1
    out = [Channel(c0.w, c0.h, c0.hshift, c0.vshift, [None] * c0.h) for _ in range(3)]
    for y in range(c0.h):
        r0, r1, r2 = c0.rows[y], c1.rows[y], c2.rows[y]
        if kind == 6:  # YCoCg-R
            o0, o1, o2 = [], [], []
            for Y, Co, Cg in zip(r0, r1, r2):
                tmp = Y - (Cg >> 1)
                G = Cg + tmp
                B = tmp - (Co >> 1)
                o0.append(B + Co)
                o1.append(G)
                o2.append(B)
        else:
            o0 = r0[:]
            o2 = [a + b for a, b in zip(r2, r0)] if third else r2[:]
            if second == 1:
                o1 = [a + b for a, b in zip(r1, r0)]
            elif second == 2:
                o1 = [b + ((a + c) >> 1) for a, b, c in zip(r0, r1, o2)]
            else:
                o1 = r1[:]
        out[0].rows[y], out[1].rows[y], out[2].rows[y] = o0, o1, o2
    image.channels[m + p0], image.channels[m + p1], image.channels[m + p2] = out


def forward_ycocg(image: ModularImage, begin_c: int) -> Transform:
    """Encoder side: RGB -> YCoCg-R (RCT type 6, no permutation)."""
    m = begin_c
    cr, cg, cb = image.channels[m], image.channels[m + 1], image.channels[m + 2]
    for y in range(cr.h):
        R, G, B = cr.rows[y], cg.rows[y], cb.rows[y]
        Yr, Cor, Cgr = [], [], []
        for r, g, b in zip(R, G, B):
            co = r - b
            tmp = b + (co >> 1)
            cg_ = g - tmp
            Yr.append(tmp + (cg_ >> 1))
            Cor.append(co)
            Cgr.append(cg_)
        cr.rows[y], cg.rows[y], cb.rows[y] = Yr, Cor, Cgr
    return Transform(RCT, begin_c=begin_c, rct_type=6)


# ===================================================================== Palette
# Implicit "delta palette" entries used for negative indices (palette.h).
_DELTA_PALETTE = [
    (0, 0, 0), (4, 4, 4), (11, 0, 0), (0, 0, -13), (0, -12, 0), (-10, -10, -10),
    (-18, -18, -18), (-27, -27, -27), (-18, -18, 0), (0, 0, -32), (-32, 0, 0), (-37, -37, -37),
    (0, -32, -32), (24, 24, 45), (50, 50, 50), (-45, -24, -24), (-24, -45, -45), (0, -24, -24),
    (-34, -34, 0), (-24, 0, -24), (-45, -45, -24), (64, 64, 64), (-32, 0, -32), (0, -32, 0),
    (-32, 0, 32), (-24, -45, -24), (45, 24, 45), (24, -24, -45), (-45, -24, 24), (80, 80, 80),
    (64, 0, 0), (0, 0, -64), (0, -64, -64), (-24, -24, 45), (96, 96, 96), (64, 64, 0),
    (45, -24, -24), (34, -34, 0), (112, 112, 112), (24, -45, -45), (45, 45, -24), (0, -32, 32),
    (24, -24, 45), (0, 96, 96), (45, -24, 24), (24, -45, -24), (-24, -45, 24), (0, -64, 0),
    (96, 0, 0), (128, 128, 128), (64, 0, 64), (144, 144, 144), (96, 96, 0), (-36, -36, 36),
    (45, -24, -45), (45, -45, -24), (0, 0, -96), (0, 128, 128), (0, 96, 0), (45, 24, -45),
    (-128, 0, 0), (24, -45, 24), (-45, 24, -45), (64, 0, -64), (64, -64, -64), (96, 0, 96),
    (45, -45, 24), (24, 45, -45), (64, 64, -64), (128, 128, 0), (0, 0, -128), (-24, 45, -45),
]
_SMALL_CUBE_OFFSET = 64  # 4x4x4 implicit colour cube follows the explicit palette


def palette_value(palette_rows, index: int, c: int, palette_size: int, bit_depth: int) -> int:
    """Look up channel ``c`` of palette entry ``index`` (GetPaletteValue).

    Indices in ``[0, palette_size)`` are explicit entries. Negative
    indices are implicit "delta" entries; indices past the end address an
    implicit 4x4x4 and then 5x5x5 colour cube.
    """
    if index < 0:
        if c >= 3:
            return 0
        index = (-(index + 1)) % (1 + 2 * (len(_DELTA_PALETTE) - 1))
        result = _DELTA_PALETTE[(index + 1) >> 1][c] * (1 if index & 1 else -1)
        if bit_depth > 8:
            result *= 1 << (bit_depth - 8)
        return result
    if index >= palette_size + _SMALL_CUBE_OFFSET:
        if c >= 3:
            return 0
        index -= palette_size + _SMALL_CUBE_OFFSET
        if c == 1:
            index //= 5
        elif c == 2:
            index //= 25
        return ((index % 5) * ((1 << bit_depth) - 1)) >> 2
    if index >= palette_size:
        if c >= 3:
            return 0
        index = (index - palette_size) >> (2 * c)
        return (((index % 4) * ((1 << bit_depth) - 1)) >> 2) + (1 << max(0, bit_depth - 3))
    return palette_rows[c][index]


def _meta_palette(image: ModularImage, begin_c: int, end_c: int, nb_colors: int, nb_deltas: int):
    """Replace channels begin_c..end_c by one index channel plus a palette
    meta channel (nb_colors+nb_deltas wide, one row per channel) at index 0."""
    _check_equal_channels(image, begin_c, end_c)
    nb = end_c - begin_c + 1
    if begin_c >= image.nb_meta_channels:
        image.nb_meta_channels += 1
    else:
        if end_c >= image.nb_meta_channels:
            raise JxlError("invalid palette channel range")
        image.nb_meta_channels += 2 - nb
    del image.channels[begin_c + 1:end_c + 1]
    image.channels.insert(0, Channel(nb_colors + nb_deltas, nb, -1, -1))


def inverse_palette(image: ModularImage, begin_c: int, nb_colors: int, nb_deltas: int,
                    predictor: int, wp_header) -> None:
    """Expand the index channel back into ``nb`` colour channels (InvPalette)."""
    if image.nb_meta_channels < 1:
        raise JxlError("palette transform without palette channel")
    palette = image.channels[0]
    nb = palette.h
    c0 = begin_c + 1
    if c0 >= len(image.channels):
        raise JxlError("palette channel out of range")
    idx_ch = image.channels[c0]
    w, h = idx_ch.w, idx_ch.h
    bit_depth = min(image.bitdepth, 24)
    psize = palette.w
    prow = palette.rows
    indices = idx_ch.rows
    outs = [Channel(w, h, idx_ch.hshift, idx_ch.vshift, [None] * h) for _ in range(nb)]

    if nb_deltas == 0 and predictor == ZERO:
        # Plain lookup. (With one channel, indices are clamped to the palette.)
        for c in range(nb):
            ch_rows = outs[c].rows
            if psize and all(0 <= i < psize for row in indices for i in row):
                lut = prow[c]
                for y in range(h):
                    ch_rows[y] = [lut[i] for i in indices[y]]
            else:
                for y in range(h):
                    if nb == 1:
                        ch_rows[y] = [palette_value(prow, min(max(i, 0), psize - 1), c, psize, bit_depth)
                                      for i in indices[y]]
                    else:
                        ch_rows[y] = [palette_value(prow, i, c, psize, bit_depth) for i in indices[y]]
    else:
        # Delta palette: entries with index < nb_deltas are added to a prediction.
        for c in range(nb):
            rows = outs[c].rows
            for y in range(h):
                rows[y] = [0] * w
            wp = WeightedPredictor(wp_header, w) if predictor == WEIGHTED else None
            for y in range(h):
                row = rows[y]
                prev = rows[y - 1] if y else None
                prev2 = rows[y - 2] if y > 1 else None
                irow = indices[y]
                for x in range(w):
                    index = irow[x]
                    entry = palette_value(prow, index, c, psize, bit_depth)
                    W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
                    wp_pred = wp.predict(x, y, N, W, NE, NW, NN)[0] if wp else 0
                    if index < nb_deltas:
                        val = entry + predict_one(predictor, W, N, NN, NW, NE, WW, NEE, wp_pred)
                    else:
                        val = entry
                    row[x] = val
                    if wp:
                        wp.update(val, x, y)
    image.channels[c0:c0 + 1] = outs
    if c0 >= image.nb_meta_channels:
        image.nb_meta_channels -= 1
    else:
        image.nb_meta_channels -= 2 - nb
    del image.channels[0]


def forward_palette(image: ModularImage, begin_c: int, num_c: int, max_colors: int) -> Transform | None:
    """Encoder side: replace ``num_c`` channels by a palette if few colours exist.

    Colours are sorted by their sum (a rough luminance) so that similar
    colours get nearby indices, which predicts better. Returns ``None`` if
    there are more than ``max_colors`` distinct colours.
    """
    chans = image.channels[begin_c:begin_c + num_c]
    w, h = chans[0].w, chans[0].h
    colors: dict[tuple, int] = {}
    for y in range(h):
        for px in zip(*(c.rows[y] for c in chans)):
            if px not in colors:
                colors[px] = 0
                if len(colors) > max_colors:
                    return None
    ordered = sorted(colors, key=lambda px: (sum(px), px))
    for i, px in enumerate(ordered):
        colors[px] = i
    index_rows = [[colors[px] for px in zip(*(c.rows[y] for c in chans))] for y in range(h)]
    palette = Channel(len(ordered), num_c, -1, -1,
                      [[px[c] for px in ordered] for c in range(num_c)])
    index_ch = Channel(w, h, chans[0].hshift, chans[0].vshift, index_rows)
    image.channels[begin_c:begin_c + num_c] = [index_ch]
    image.channels.insert(0, palette)
    image.nb_meta_channels += 1
    return Transform(PALETTE, begin_c=begin_c, num_c=num_c, nb_colors=len(ordered),
                     nb_deltas=0, predictor=ZERO)


# ===================================================================== Squeeze
MAX_FIRST_PREVIEW_SIZE = 8


def _smooth_tendency(B: int, a: int, n: int) -> int:
    """Expected difference between two samples given their neighbours' averages."""
    diff = 0
    if B >= a >= n:
        diff = tdiv(4 * B - 3 * n - a + 6, 12)
        if diff - (diff & 1) > 2 * (B - a):
            diff = 2 * (B - a) + 1
        if diff + (diff & 1) > 2 * (a - n):
            diff = 2 * (a - n)
    elif B <= a <= n:
        diff = 4 * B - 3 * n - a - 6
        diff = -((-diff) // 12) if diff < 0 else diff // 12
        if diff + (diff & 1) < 2 * (B - a):
            diff = 2 * (B - a) - 1
        if diff - (diff & 1) < 2 * (a - n):
            diff = 2 * (a - n)
    return diff


def _default_squeeze_params(image: ModularImage) -> list[SqueezeParams]:
    nb = len(image.channels) - image.nb_meta_channels
    first = image.channels[image.nb_meta_channels]
    w, h = first.w, first.h
    params = []
    if nb > 2 and image.channels[image.nb_meta_channels + 1].w == w \
            and image.channels[image.nb_meta_channels + 1].h == h:
        # Squeeze chroma once more in each direction (like 4:2:0).
        params.append(SqueezeParams(True, False, image.nb_meta_channels + 1, 2))
        params.append(SqueezeParams(False, False, image.nb_meta_channels + 1, 2))
    wide = w > h
    if not wide and h > MAX_FIRST_PREVIEW_SIZE:
        params.append(SqueezeParams(False, True, image.nb_meta_channels, nb))
        h = (h + 1) // 2
    while w > MAX_FIRST_PREVIEW_SIZE or h > MAX_FIRST_PREVIEW_SIZE:
        if w > MAX_FIRST_PREVIEW_SIZE:
            params.append(SqueezeParams(True, True, image.nb_meta_channels, nb))
            w = (w + 1) // 2
        if h > MAX_FIRST_PREVIEW_SIZE:
            params.append(SqueezeParams(False, True, image.nb_meta_channels, nb))
            h = (h + 1) // 2
    return params


def _meta_squeeze(image: ModularImage, params: list[SqueezeParams]) -> None:
    """Each squeeze halves a channel and inserts a residual channel."""
    if not params:
        params.extend(_default_squeeze_params(image))
    for p in params:
        begin, end = p.begin_c, p.begin_c + p.num_c - 1
        if begin < 0 or end >= len(image.channels) or end < begin:
            raise JxlError("invalid squeeze channel range")
        if begin < image.nb_meta_channels:
            if end >= image.nb_meta_channels or not p.in_place:
                raise JxlError("invalid squeeze of meta channels")
            image.nb_meta_channels += p.num_c
        offset = end + 1 if p.in_place else len(image.channels)
        for c in range(begin, end + 1):
            ch = image.channels[c]
            if ch.w == 0 or ch.h == 0:
                raise JxlError("squeezing an empty channel")
            w, h = ch.w, ch.h
            if p.horizontal:
                ch.w = (w + 1) // 2
                if ch.hshift >= 0:
                    ch.hshift += 1
                rw, rh = w - ch.w, h
            else:
                ch.h = (h + 1) // 2
                if ch.vshift >= 0:
                    ch.vshift += 1
                rw, rh = w, h - ch.h
            ch.rows = [[0] * ch.w for _ in range(ch.h)]
            image.channels.insert(offset + (c - begin), Channel(rw, rh, ch.hshift, ch.vshift))


def inverse_squeeze(image: ModularImage, params: list[SqueezeParams]) -> None:
    """Undo squeezes in reverse order (InvSqueeze / InvHSqueeze / InvVSqueeze)."""
    for p in reversed(params):
        begin, end = p.begin_c, p.begin_c + p.num_c - 1
        offset = end + 1 if p.in_place else len(image.channels) + begin - end - 1
        if begin < image.nb_meta_channels:
            image.nb_meta_channels -= p.num_c
        for c in range(begin, end + 1):
            rc = offset + c - begin
            chin, res = image.channels[c], image.channels[rc]
            if chin.w < res.w or chin.h < res.h:
                raise JxlError("corrupted squeeze transform")
            if p.horizontal:
                image.channels[c] = _unsqueeze_h(chin, res)
            else:
                image.channels[c] = _unsqueeze_v(chin, res)
        del image.channels[offset:offset + (end - begin + 1)]


def _unsqueeze_h(chin: Channel, res: Channel) -> Channel:
    new_hshift = chin.hshift - 1 if chin.hshift > 0 else chin.hshift
    out_w = chin.w + res.w
    out = Channel(out_w, chin.h, new_hshift, chin.vshift)
    if res.w == 0:
        out.rows = chin.rows
        return out
    for y in range(chin.h):
        avg_row, res_row, o = chin.rows[y], res.rows[y], out.rows[y]
        for x in range(res.w):
            avg = avg_row[x]
            next_avg = avg_row[x + 1] if x + 1 < chin.w else avg
            left = o[2 * x - 1] if x else avg
            diff = res_row[x] + _smooth_tendency(left, avg, next_avg)
            A = avg + tdiv(diff, 2) if diff >= 0 else avg - ((-diff) // 2)
            o[2 * x] = A
            o[2 * x + 1] = A - diff
        if out_w & 1:
            o[out_w - 1] = avg_row[chin.w - 1]
    return out


def _unsqueeze_v(chin: Channel, res: Channel) -> Channel:
    new_vshift = chin.vshift - 1 if chin.vshift > 0 else chin.vshift
    out_h = chin.h + res.h
    out = Channel(chin.w, out_h, chin.hshift, new_vshift)
    if res.h == 0:
        out.rows = chin.rows
        return out
    for y in range(res.h):
        p_avg = chin.rows[y]
        p_navg = chin.rows[y + 1] if y + 1 < chin.h else p_avg
        p_out, p_nout = out.rows[2 * y], out.rows[2 * y + 1]
        p_top = out.rows[2 * y - 1] if y else p_avg
        r = res.rows[y]
        for x in range(chin.w):
            avg = p_avg[x]
            diff = r[x] + _smooth_tendency(p_top[x], avg, p_navg[x])
            v = avg + tdiv(diff, 2) if diff >= 0 else avg - ((-diff) // 2)
            p_out[x] = v
            p_nout[x] = v - diff
    if out_h & 1:
        out.rows[out_h - 1] = chin.rows[chin.h - 1][:]
    return out
