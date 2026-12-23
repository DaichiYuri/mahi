"""Decoding a modular sub-bitstream (ModularDecode in encoding.cc).

A modular stream consists of a GroupHeader (use the global tree or not, WP
parameters, list of transforms), an optional local MA tree with
histograms, and then the entropy-coded residuals of every channel, in
order, one row at a time.
"""

from __future__ import annotations

from ..bitstream import BitReader, JxlError
from ..entropy import EntropyCode, SymbolReader, decode_histograms
from ..fields import Val, BitsOffset, read_u32, unpack_signed
from .image import ModularImage
from .predict import (WeightedHeader, WeightedPredictor, predict_one, neighbors,
                      reference_properties, NUM_NONREF_PROPERTIES, EXTRA_PROPS_PER_CHANNEL,
                      GRADIENT, ZERO, clamped_gradient)
from .transforms import Transform
from .tree import decode_tree, filter_tree


class GroupHeader:
    """use_global_tree, WP header and transform list of a modular stream."""

    def __init__(self):
        self.use_global_tree = False
        self.wp_header = WeightedHeader()
        self.transforms: list[Transform] = []

    @staticmethod
    def read(br: BitReader) -> "GroupHeader":
        gh = GroupHeader()
        gh.use_global_tree = br.read_bool()
        gh.wp_header = WeightedHeader.read(br)
        n = read_u32(br, Val(0), Val(1), BitsOffset(4, 2), BitsOffset(8, 18))
        gh.transforms = [Transform.read(br) for _ in range(n)]
        return gh


class GlobalTree:
    """A tree plus its entropy code, shared by every stream of a frame."""

    def __init__(self, tree, code: EntropyCode):
        self.tree = tree
        self.code = code


def modular_decode(br: BitReader, image: ModularImage, stream_id: int,
                   global_tree: GlobalTree | None, max_chan_size: int = 0xFFFFFF) -> GroupHeader:
    """Decode one modular stream into ``image`` (transforms are NOT undone).

    Channels larger than ``max_chan_size`` (other than meta channels) and
    every channel after them are skipped: in the global stream those are
    left for the per-group streams.
    """
    if not image.channels:
        return GroupHeader()
    header = GroupHeader.read(br)
    br.check_bounds("modular group header")
    image.transforms = list(header.transforms)
    for t in image.transforms:
        t.meta_apply(image)

    # Which channels does this stream contain?
    todo = []
    distance_multiplier = 0
    for i, ch in enumerate(image.channels):
        if i >= image.nb_meta_channels and (ch.w > max_chan_size or ch.h > max_chan_size):
            break
        if ch.w and ch.h:
            todo.append(i)
            distance_multiplier = max(distance_multiplier, ch.w)
    if not todo:
        return header

    if header.use_global_tree:
        if global_tree is None:
            raise JxlError("stream requests a global tree, but none was sent")
        tree, code = global_tree.tree, global_tree.code
    else:
        limit = 1024 + sum(image.channels[i].w * image.channels[i].h for i in todo)
        tree = decode_tree(br, min(1 << 20, limit))
        code = decode_histograms(br, (len(tree) + 1) // 2)

    reader = SymbolReader(code, br, distance_multiplier)
    for i in todo:
        decode_channel(reader, tree, header.wp_header, image, i, stream_id)
        br.check_bounds("modular channel data")
    if not reader.check_final_state():
        raise JxlError("ANS final state mismatch in modular stream")
    return header


def decode_channel(reader: SymbolReader, tree, wp_header: WeightedHeader,
                   image: ModularImage, ci: int, stream_id: int) -> None:
    """Decode all samples of channel ``ci`` (DecodeModularChannelMAANS).

    For each pixel: compute properties, walk the (specialised) MA tree to
    a leaf, read the residual under the leaf's context, and add the
    prediction: ``value = unpack_signed(residual) * mul + offset + pred``.
    """
    ch = image.channels[ci]
    w, h = ch.w, ch.h
    nodes, num_props, uses_wp = filter_tree(tree, ci, stream_id)
    cmap = reader.cmap
    rows = ch.rows
    read = reader.read_clustered

    if image.bitdepth > 24:
        # 32-bit (e.g. float) samples can overflow libjxl's int32 arithmetic;
        # emulate its wraparound exactly in a slower dedicated loop.
        _decode_channel_wrapping(reader, nodes, num_props, uses_wp, wp_header, image, ci, stream_id)
        return

    # ---- Fast path: a single leaf without the weighted predictor. ----
    if len(nodes) == 1 and not uses_wp:
        _, ctx, pred, offset, mul = nodes[0]
        cluster = cmap[ctx]
        if pred == ZERO and mul == 1:
            for y in range(h):
                row = rows[y]
                for x in range(w):
                    v = read(cluster)
                    row[x] = ((v >> 1) if not v & 1 else -((v + 1) >> 1)) + offset
            return
        if pred == GRADIENT and mul == 1:
            for y in range(h):
                row = rows[y]
                prev = rows[y - 1] if y else None
                for x in range(w):
                    v = read(cluster)
                    r = (v >> 1) if not v & 1 else -((v + 1) >> 1)
                    if y == 0:
                        p = row[x - 1] if x else 0
                    elif x == 0:
                        p = prev[0]
                    else:
                        W = row[x - 1]
                        N = prev[x]
                        NW = prev[x - 1]
                        p = clamped_gradient(N, W, NW)
                    row[x] = r + offset + p
            return
        for y in range(h):
            row = rows[y]
            prev = rows[y - 1] if y else None
            prev2 = rows[y - 2] if y > 1 else None
            for x in range(w):
                W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
                v = read(cluster)
                row[x] = unpack_signed(v) * mul + offset + predict_one(pred, W, N, NN, NW, NE, WW, NEE, 0)
        return

    # ---- General path: full property vector + tree walk per pixel. ----
    num_ref = (num_props - NUM_NONREF_PROPERTIES) // EXTRA_PROPS_PER_CHANNEL
    props = [0] * num_props
    props[0] = ci
    props[1] = stream_id
    wp = WeightedPredictor(wp_header, w) if uses_wp else None
    # Map leaf contexts to clusters once.
    nodes = [n if n[0] >= 0 else (-1, cmap[n[1]], n[2], n[3], n[4]) for n in nodes]
    for y in range(h):
        row = rows[y]
        prev = rows[y - 1] if y else None
        prev2 = rows[y - 2] if y > 1 else None
        props[2] = y
        props[9] = 0
        refs = reference_properties(image.channels, ci, y, num_ref, w) if num_ref else None
        for x in range(w):
            W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
            props[3] = x
            props[4] = N if N >= 0 else -N
            props[5] = W if W >= 0 else -W
            props[6] = N
            props[7] = W
            props[8] = W - props[9]          # uses props[9] of the previous pixel
            props[9] = W + N - NW
            props[10] = W - NW
            props[11] = NW - N
            props[12] = N - NE
            props[13] = N - NN
            props[14] = W - WW
            if wp is not None:
                wp_pred, props[15] = wp.predict(x, y, N, W, NE, NW, NN)
            else:
                wp_pred = 0
            if refs is not None:
                props[16:] = refs[x]
            n = nodes[0]
            while n[0] >= 0:
                n = nodes[n[2]] if props[n[0]] > n[1] else nodes[n[3]]
            _, cluster, pred, offset, mul = n
            v = read(cluster)
            val = ((v >> 1) if not v & 1 else -((v + 1) >> 1)) * mul + offset \
                + predict_one(pred, W, N, NN, NW, NE, WW, NEE, wp_pred)
            row[x] = val
            if wp is not None:
                wp.update(val, x, y)


def _w32(v: int) -> int:
    """Wrap to a signed 32-bit integer, like a C++ int32_t cast."""
    return ((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _decode_channel_wrapping(reader, nodes, num_props, uses_wp, wp_header, image, ci, stream_id):
    """Same as the general path of :func:`decode_channel`, but every stored
    sample, property and gradient is wrapped to int32 as in libjxl. Only
    needed for >24-bit channels, where float bit patterns are coded as ints."""
    ch = image.channels[ci]
    w, h, rows = ch.w, ch.h, ch.rows
    cmap = reader.cmap
    num_ref = (num_props - NUM_NONREF_PROPERTIES) // EXTRA_PROPS_PER_CHANNEL
    props = [0] * num_props
    props[0], props[1] = ci, stream_id
    wp = WeightedPredictor(wp_header, w, wrap=True) if uses_wp else None
    nodes = [n if n[0] >= 0 else (-1, cmap[n[1]], n[2], n[3], n[4]) for n in nodes]
    for y in range(h):
        row = rows[y]
        prev = rows[y - 1] if y else None
        prev2 = rows[y - 2] if y > 1 else None
        props[2] = y
        props[9] = 0
        refs = reference_properties(image.channels, ci, y, num_ref, w) if num_ref else None
        for x in range(w):
            W, N, NW, NE, WW, NN, NEE = neighbors(row, prev, prev2, x, y, w)
            props[3] = x
            props[4] = _w32(abs(N))
            props[5] = _w32(abs(W))
            props[6] = N
            props[7] = W
            props[8] = _w32(W - props[9])
            props[9] = _w32(W + N - NW)
            props[10] = _w32(W - NW)
            props[11] = _w32(NW - N)
            props[12] = _w32(N - NE)
            props[13] = _w32(N - NN)
            props[14] = _w32(W - WW)
            wp_pred = 0
            if wp is not None:
                wp_pred, e = wp.predict(x, y, N, W, NE, NW, NN)
                props[15] = _w32(e)
            if refs is not None:
                props[16:] = [_w32(r) for r in refs[x]]
            n = nodes[0]
            while n[0] >= 0:
                n = nodes[n[2]] if props[n[0]] > n[1] else nodes[n[3]]
            _, cluster, pred, offset, mul = n
            if pred == GRADIENT:
                g = _w32(W + N - NW)
                lo, hi = (N, W) if N < W else (W, N)
                p = lo if NW > hi else (hi if NW < lo else g)
            else:
                p = predict_one(pred, W, N, NN, NW, NE, WW, NEE, wp_pred)
            v = reader.read_clustered(cluster)
            val = _w32(unpack_signed(v) * mul + offset + p)
            row[x] = val
            if wp is not None:
                wp.update(val, x, y)
