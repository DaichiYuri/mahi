"""Meta-adaptive (MA) trees: decoding, encoding and specialisation.

Ports lib/jxl/modular/encoding/dec_ma.cc and FilterTree in encoding.cc.

An MA tree is a binary decision tree over the per-pixel *properties*
(see :mod:`mahi.modular.predict`). An inner node tests
``property > splitval`` and goes to its left child if true, otherwise to
its right child. A leaf says which predictor to use, plus an offset and
multiplier, and which entropy *context* codes the residual. Leaves are
numbered in breadth-first order, and that number is the context.

The tree itself is entropy coded with 6 contexts, in breadth-first order.
"""

from __future__ import annotations

from ..bitstream import JxlError
from ..entropy import decode_histograms, SymbolReader
from ..fields import unpack_signed, pack_signed
from .predict import NUM_NONREF_PROPERTIES, EXTRA_PROPS_PER_CHANNEL, NUM_PREDICTORS, \
    WP_PROPERTY, WEIGHTED

SPLIT_VAL_CTX, PROPERTY_CTX, PREDICTOR_CTX, OFFSET_CTX, MUL_LOG_CTX, MUL_BITS_CTX = range(6)
NUM_TREE_CONTEXTS = 6
MAX_TREE_SIZE = 1 << 22


class Node:
    """A tree node. ``prop == -1`` marks a leaf."""

    __slots__ = ("prop", "splitval", "lchild", "rchild", "predictor", "offset", "multiplier", "ctx")

    def __init__(self, prop=-1, splitval=0, lchild=0, rchild=0, predictor=0, offset=0,
                 multiplier=1, ctx=0):
        self.prop = prop
        self.splitval = splitval
        self.lchild = lchild          # taken when properties[prop] > splitval
        self.rchild = rchild
        self.predictor = predictor
        self.offset = offset
        self.multiplier = multiplier
        self.ctx = ctx                # leaf: context id (breadth-first leaf index)

    def __repr__(self) -> str:
        if self.prop < 0:
            return f"Leaf(ctx={self.ctx}, pred={self.predictor}, off={self.offset}, mul={self.multiplier})"
        return f"Split(p{self.prop} > {self.splitval} ? {self.lchild} : {self.rchild})"


def decode_tree(br, size_limit: int = MAX_TREE_SIZE) -> list[Node]:
    """Read an MA tree (DecodeTree): its own histograms, then the nodes."""
    code = decode_histograms(br, NUM_TREE_CONTEXTS)
    if code.degenerate_symbols and code.degenerate_symbols[code.context_map[PROPERTY_CTX]] > 0:
        raise JxlError("infinite MA tree")
    reader = SymbolReader(code, br)
    tree: list[Node] = []
    to_decode = 1
    leaf_id = 0
    while to_decode > 0:
        if len(tree) > min(size_limit, MAX_TREE_SIZE):
            raise JxlError("MA tree too large")
        to_decode -= 1
        prop = reader.read(PROPERTY_CTX) - 1
        if prop > 255:
            raise JxlError("invalid MA tree property")
        if prop == -1:
            predictor = reader.read(PREDICTOR_CTX)
            if predictor >= NUM_PREDICTORS:
                raise JxlError("invalid predictor in MA tree")
            offset = unpack_signed(reader.read(OFFSET_CTX))
            mul_log = reader.read(MUL_LOG_CTX)
            if mul_log >= 31:
                raise JxlError("invalid multiplier")
            mul_bits = reader.read(MUL_BITS_CTX)
            if mul_bits >= (1 << (31 - mul_log)) - 1:
                raise JxlError("invalid multiplier")
            tree.append(Node(-1, predictor=predictor, offset=offset,
                             multiplier=(mul_bits + 1) << mul_log, ctx=leaf_id))
            leaf_id += 1
        else:
            splitval = unpack_signed(reader.read(SPLIT_VAL_CTX))
            # Children are the next two nodes still to be read (BFS order).
            n = len(tree)
            tree.append(Node(prop, splitval, n + to_decode + 1, n + to_decode + 2))
            to_decode += 2
    if not reader.check_final_state():
        raise JxlError("MA tree ANS final state mismatch")
    _validate_tree(tree)
    return tree


def _validate_tree(tree: list[Node]) -> None:
    """Check every split leaves both children a non-empty range (ValidateTree).

    Walking down the tree, each property's possible values shrink to an
    interval [lo, hi]. A split value outside that interval would make one
    child unreachable, which libjxl rejects.
    """
    INF = 1 << 62
    stack = [(0, {}, 0)]
    while stack:
        idx, ranges, depth = stack.pop()
        if depth >= 2048:
            raise JxlError("MA tree too deep")
        n = tree[idx]
        if n.prop < 0:
            continue
        lo, hi = ranges.get(n.prop, (-INF, INF))
        if lo > n.splitval or hi <= n.splitval:
            raise JxlError("invalid MA tree (empty range)")
        left = dict(ranges)
        left[n.prop] = (n.splitval + 1, hi)
        right = dict(ranges)
        right[n.prop] = (lo, n.splitval)
        stack.append((n.lchild, left, depth + 1))
        stack.append((n.rchild, right, depth + 1))


def filter_tree(tree: list[Node], channel: int, stream_id: int):
    """Specialise ``tree`` for fixed static properties (FilterTree).

    Properties 0 (channel) and 1 (stream id) are constant for a channel, so
    those decisions can be made once. Returns ``(nodes, num_props, uses_wp)``
    where ``nodes`` is a compact tree of tuples:

    * inner: ``(prop, splitval, left_index, right_index)``
    * leaf:  ``(-1, ctx, predictor, offset, multiplier)``
    """
    static = (channel, stream_id)
    out: list[tuple] = []
    max_prop = -1
    uses_wp = False

    def resolve(i: int) -> int:
        n = tree[i]
        while 0 <= n.prop < 2:
            i = n.lchild if static[n.prop] > n.splitval else n.rchild
            n = tree[i]
        return i

    # Breadth-first copy so the result is compact and iterative.
    queue = [resolve(0)]
    head = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        n = tree[i]
        if n.prop < 0:
            out.append((-1, n.ctx, n.predictor, n.offset, n.multiplier))
            uses_wp |= n.predictor == WEIGHTED
        else:
            max_prop = max(max_prop, n.prop)
            uses_wp |= n.prop == WP_PROPERTY
            out.append([n.prop, n.splitval, 0, 0])
            queue.append(resolve(n.lchild))
            queue.append(resolve(n.rchild))
    # Fill in child indices: children were appended in queue order.
    child = 1
    for idx in range(len(out)):
        if out[idx][0] >= 0:
            out[idx][2] = child
            out[idx][3] = child + 1
            out[idx] = tuple(out[idx])
            child += 2
    num_props = max_prop + 1
    if num_props > NUM_NONREF_PROPERTIES:
        extra = num_props - NUM_NONREF_PROPERTIES
        num_props = NUM_NONREF_PROPERTIES + -(-extra // EXTRA_PROPS_PER_CHANNEL) * EXTRA_PROPS_PER_CHANNEL
    else:
        num_props = NUM_NONREF_PROPERTIES
    return out, num_props, uses_wp


# ---------------------------------------------------------------- encoder side
def tree_tokens(tree: list[Node]) -> list[tuple[int, int]]:
    """Serialise a tree into (context, value) pairs, in BFS order.

    ``tree[0]`` is the root and nodes must already be in BFS order with
    children at the indices :func:`decode_tree` will assign.
    """
    tokens = []
    for n in tree:
        tokens.append((PROPERTY_CTX, n.prop + 1))
        if n.prop < 0:
            tokens.append((PREDICTOR_CTX, n.predictor))
            tokens.append((OFFSET_CTX, pack_signed(n.offset)))
            mul = n.multiplier
            mul_log = (mul & -mul).bit_length() - 1
            tokens.append((MUL_LOG_CTX, mul_log))
            tokens.append((MUL_BITS_CTX, (mul >> mul_log) - 1))
        else:
            tokens.append((SPLIT_VAL_CTX, pack_signed(n.splitval)))
    return tokens


def bfs_order(root) -> list[Node]:
    """Turn a nested encoder tree into the flat BFS layout the decoder uses.

    ``root`` is either ``("leaf", predictor, ...)`` or
    ``("split", prop, splitval, left, right, ...)``. Leaf contexts are assigned
    in BFS order, matching :func:`decode_tree`.
    """
    flat: list[Node] = []
    queue = [root]
    head = 0
    leaf_id = 0
    while head < len(queue):
        item = queue[head]
        head += 1
        if item[0] == "leaf":
            flat.append(Node(-1, predictor=item[1], ctx=leaf_id))
            leaf_id += 1
        else:
            _, prop, splitval, left, right = item[:5]
            flat.append(Node(prop, splitval))
            queue.append(left)
            queue.append(right)
    child = 1
    for n in flat:
        if n.prop >= 0:
            n.lchild, n.rchild = child, child + 1
            child += 2
    return flat
