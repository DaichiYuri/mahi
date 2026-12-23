"""Entropy decoding: hybrid integers, prefix codes, ANS, context maps, LZ77.

Ports lib/jxl/dec_ans.{h,cc}, ans_common.{h,cc}, dec_huffman.cc,
huffman_table.cc and dec_context_map.cc.

Every entropy-coded stream in JPEG XL has the same shape:

1. A *histogram section* (:func:`decode_histograms`). It holds the optional
   LZ77 parameters, a *context map* (which clusters the many contexts into
   fewer histograms), the choice of coder (prefix codes or ANS), one
   :class:`HybridUintConfig` per cluster, and the histograms themselves.
2. A *symbol reader* (:class:`SymbolReader`) that decodes integers one at a
   time, each under a context chosen by the caller.

Integers are split into a *token* that is entropy coded and some raw *extra
bits* (the "hybrid uint" scheme), so large values need only a small alphabet.
"""

from __future__ import annotations

from .bitstream import BitReader, JxlError
from .fields import read_u32, Val, BitsOffset

ANS_LOG_TAB_SIZE = 12
ANS_TAB_SIZE = 1 << ANS_LOG_TAB_SIZE
ANS_SIGNATURE = 0x13          # final ANS state must equal this << 16
PREFIX_MAX_BITS = 15
LZ77_WINDOW_SIZE = 1 << 20
LZ77_WINDOW_MASK = LZ77_WINDOW_SIZE - 1

# (dx, dy) offsets for LZ77 "special distances" (dec_ans.h). With a
# distance multiplier equal to the image width, small codes mean "copy from
# the pixel directly above", "above-left", and so on.
SPECIAL_DISTANCES = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1),
    (2, 2), (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3),
    (3, 2), (-3, 2), (0, 4), (4, 0), (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3),
    (2, 4), (-2, 4), (4, 2), (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0),
    (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2), (4, 4), (-4, 4),
    (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1),
    (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6),
    (6, 3), (-6, 3), (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1),
    (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2), (3, 7), (-3, 7),
    (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5), (8, 0), (4, 7), (-4, 7), (7, 4),
    (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5),
    (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
]


def ceil_log2(x: int) -> int:
    """CeilLog2Nonzero: smallest k with 2**k >= x (x >= 1)."""
    return (x - 1).bit_length()


def floor_log2(x: int) -> int:
    return x.bit_length() - 1


# ===================================================================== hybrid uint
class HybridUintConfig:
    """How an integer is split into a token and raw bits.

    Values below ``2**split_exponent`` are their own token. Larger values
    keep their top ``msb_in_token`` bits (after the leading 1) and bottom
    ``lsb_in_token`` bits in the token, together with the bit length; the
    middle bits are sent raw.
    """

    __slots__ = ("split_exponent", "split_token", "msb_in_token", "lsb_in_token")

    def __init__(self, split_exponent: int = 4, msb_in_token: int = 2, lsb_in_token: int = 0):
        self.split_exponent = split_exponent
        self.split_token = 1 << split_exponent
        self.msb_in_token = msb_in_token
        self.lsb_in_token = lsb_in_token

    def encode(self, value: int) -> tuple[int, int, int]:
        """Return ``(token, nbits, bits)`` for ``value``."""
        if value < self.split_token:
            return value, 0, 0
        msb, lsb = self.msb_in_token, self.lsb_in_token
        n = value.bit_length() - 1
        m = value - (1 << n)
        token = (self.split_token
                 + ((n - self.split_exponent) << (msb + lsb))
                 + ((m >> (n - msb)) << lsb)
                 + (m & ((1 << lsb) - 1)))
        nbits = n - msb - lsb
        bits = (value >> lsb) & ((1 << nbits) - 1)
        return token, nbits, bits

    def read_value(self, token: int, br: BitReader) -> int:
        """Reconstruct the integer from its token plus raw bits from ``br``."""
        if token < self.split_token:
            return token
        msb, lsb = self.msb_in_token, self.lsb_in_token
        nbits = (self.split_exponent - (msb + lsb) + ((token - self.split_token) >> (msb + lsb))) & 31
        low = token & ((1 << lsb) - 1)
        token >>= lsb
        bits = br.read(nbits)
        return (((((1 << msb) | (token & ((1 << msb) - 1))) << nbits) | bits) << lsb) | low


def decode_uint_config(br: BitReader, log_alpha_size: int) -> HybridUintConfig:
    """Read a HybridUintConfig (DecodeUintConfig in dec_ans.cc)."""
    split_exponent = br.read(ceil_log2(log_alpha_size + 1))
    msb = lsb = 0
    if split_exponent != log_alpha_size:
        msb = br.read(ceil_log2(split_exponent + 1))
        if msb > split_exponent:
            raise JxlError("invalid HybridUintConfig")
        lsb = br.read(ceil_log2(split_exponent - msb + 1))
    if msb + lsb > split_exponent:
        raise JxlError("invalid HybridUintConfig")
    return HybridUintConfig(split_exponent, msb, lsb)


# ===================================================================== prefix codes
def build_prefix_table(code_lengths: list[int]) -> tuple[int, list[int]]:
    """Build a canonical-Huffman lookup table from per-symbol code lengths.

    Codes are canonical (assigned in order of (length, symbol)) and stored
    bit-reversed, because the stream is read LSB-first. The table is
    indexed by the next ``max_len`` peeked bits; each entry is
    ``(symbol << 4) | length``. A code with a single symbol uses 0 bits.

    Returns ``(max_len, table)``.
    """
    used = [(l, s) for s, l in enumerate(code_lengths) if l]
    if not used:
        raise JxlError("empty prefix code")
    if len(used) == 1:
        return 0, [used[0][1] << 4]
    used.sort()
    max_len = used[-1][0]
    table = [0] * (1 << max_len)
    code = 0
    prev_len = used[0][0]
    for length, sym in used:
        code <<= (length - prev_len)
        prev_len = length
        # Reverse the `length` low bits of `code` (MSB-first -> LSB-first).
        rev = int(format(code, f"0{length}b")[::-1], 2)
        entry = (sym << 4) | length
        for idx in range(rev, 1 << max_len, 1 << length):
            table[idx] = entry
        code += 1
    if code != (1 << max_len):  # Kraft sum must be exactly 1
        raise JxlError("incomplete or over-subscribed prefix code")
    return max_len, table


_CODE_LENGTH_CODE_ORDER = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15]
# Static code for the code-length-code lengths: 4 peeked bits -> (nbits, value).
_CLCL_HUFF = [(2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 1),
              (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 5)]


def _read_simple_prefix_code(br: BitReader, alphabet_size: int) -> list[int]:
    """A 'simple' prefix code lists 1-4 symbols explicitly (ReadSimpleCode)."""
    max_bits = floor_log2(alphabet_size - 1) + 1 if alphabet_size > 1 else 0
    num_symbols = br.read(2) + 1
    symbols = [br.read(max_bits) for _ in range(num_symbols)]
    if any(s >= alphabet_size for s in symbols) or len(set(symbols)) != num_symbols:
        raise JxlError("invalid simple prefix code")
    lengths = [0] * alphabet_size
    if num_symbols == 1:
        lengths[symbols[0]] = 1  # single symbol -> 0-bit code (see builder)
    elif num_symbols == 2:
        lengths[symbols[0]] = lengths[symbols[1]] = 1
    elif num_symbols == 3:
        lengths[symbols[0]] = 1
        lengths[symbols[1]] = lengths[symbols[2]] = 2
    else:
        if br.read(1):  # "tree select": lengths 1, 2, 3, 3
            lengths[symbols[0]] = 1
            lengths[symbols[1]] = 2
            lengths[symbols[2]] = lengths[symbols[3]] = 3
        else:
            for s in symbols:
                lengths[s] = 2
    return lengths


def read_prefix_code(br: BitReader, alphabet_size: int) -> tuple[int, list[int]]:
    """Read one prefix code (HuffmanDecodingData::ReadFromBitStream).

    The format is the one used by Brotli: either a simple code, or code
    lengths which are themselves prefix-coded with a 'code length code'.
    """
    simple_or_skip = br.read(2)
    if simple_or_skip == 1:
        return build_prefix_table(_read_simple_prefix_code(br, alphabet_size))

    # 1) Lengths of the code-length code (each 0..5), in a fixed order.
    clcl = [0] * 18
    space = 32
    num_codes = 0
    for i in range(simple_or_skip, 18):
        if space <= 0:
            break
        nbits, v = _CLCL_HUFF[br.peek(4)]
        br.consume(nbits)
        clcl[_CODE_LENGTH_CODE_ORDER[i]] = v
        if v:
            space -= 32 >> v
            num_codes += 1
    if not (num_codes == 1 or space == 0):
        raise JxlError("invalid code length code")
    cl_bits, cl_table = build_prefix_table(clcl)

    # 2) The actual code lengths, with run-length codes 16 (repeat previous
    #    non-zero length) and 17 (repeat zero). Consecutive repeat codes
    #    extend the previous run multiplicatively, as in Brotli.
    lengths = [0] * alphabet_size
    symbol = 0
    prev_len = 8
    repeat = 0
    repeat_len = 0
    space = 1 << 15
    while symbol < alphabet_size and space > 0:
        e = cl_table[br.peek(cl_bits)] if cl_bits else cl_table[0]
        br.consume(e & 15 if cl_bits else 0)
        code_len = e >> 4
        if code_len < 16:
            repeat = 0
            lengths[symbol] = code_len
            symbol += 1
            if code_len:
                prev_len = code_len
                space -= 32768 >> code_len
        else:
            extra_bits = code_len - 14
            new_len = prev_len if code_len == 16 else 0
            if repeat_len != new_len:
                repeat = 0
                repeat_len = new_len
            old_repeat = repeat
            if repeat > 0:
                repeat = (repeat - 2) << extra_bits
            repeat += br.read(extra_bits) + 3
            delta = repeat - old_repeat
            if symbol + delta > alphabet_size:
                raise JxlError("prefix code length run too long")
            for k in range(delta):
                lengths[symbol + k] = repeat_len
            symbol += delta
            if repeat_len:
                space -= delta << (15 - repeat_len)
    if space != 0:
        raise JxlError("prefix code lengths do not form a complete code")
    return build_prefix_table(lengths)


# ===================================================================== ANS
def _var_len_uint8(br: BitReader) -> int:
    if br.read(1):
        n = br.read(3)
        return 1 if n == 0 else br.read(n) + (1 << n)
    return 0


def _var_len_uint16(br: BitReader) -> int:
    if br.read(1):
        n = br.read(4)
        return 1 if n == 0 else br.read(n) + (1 << n)
    return 0


# 7 peeked bits -> (bits consumed, logcount + 1) for ANS histogram coding.
_LOGCOUNT_HUFF = [
    (3, 10), (7, 12), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (5, 0), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (6, 11), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (5, 0), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (7, 13), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (5, 0), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (6, 11), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
    (3, 10), (5, 0), (3, 7), (4, 3), (3, 6), (3, 8), (3, 9), (4, 5),
    (3, 10), (4, 4), (3, 7), (4, 1), (3, 6), (3, 8), (3, 9), (4, 2),
]


def _population_count_precision(logcount: int, shift: int) -> int:
    r = min(logcount, shift - ((ANS_LOG_TAB_SIZE - logcount) >> 1))
    return max(r, 0)


def read_ans_histogram(br: BitReader, precision_bits: int = ANS_LOG_TAB_SIZE) -> list[int]:
    """Read one ANS frequency table summing to 2**12 (ReadHistogram).

    Three forms exist: a 'simple' one/two-symbol table, a 'flat' table, and
    a general table. In the general table each count is sent as its
    logarithm (prefix-coded with a static table) plus some precision bits.
    The largest count is left out and implied by the total.
    """
    total_range = 1 << precision_bits
    if br.read(1):  # simple code
        num_symbols = br.read(1) + 1
        symbols = [_var_len_uint8(br) for _ in range(num_symbols)]
        counts = [0] * (max(symbols) + 1)
        if num_symbols == 1:
            counts[symbols[0]] = total_range
        else:
            if symbols[0] == symbols[1]:
                raise JxlError("invalid ANS histogram")
            counts[symbols[0]] = br.read(precision_bits)
            counts[symbols[1]] = total_range - counts[symbols[0]]
        return counts

    if br.read(1):  # flat histogram
        alphabet_size = _var_len_uint8(br) + 1
        base, rem = divmod(total_range, alphabet_size)
        return [base + 1 if i < rem else base for i in range(alphabet_size)]

    # General histogram. First the 'shift' that controls count precision.
    upper_bound_log = floor_log2(ANS_LOG_TAB_SIZE + 1)
    log = 0
    while log < upper_bound_log and br.read(1):
        log += 1
    shift = (br.read(log) | (1 << log)) - 1
    if shift > ANS_LOG_TAB_SIZE + 1:
        raise JxlError("invalid ANS histogram shift")

    length = _var_len_uint8(br) + 3
    counts = [0] * length
    logcounts = [0] * length
    same = [0] * length  # RLE run length starting at index i (if any)
    omit_log, omit_pos = -1, -1
    i = 0
    while i < length:
        nbits, v = _LOGCOUNT_HUFF[br.peek(7)]
        br.consume(nbits)
        logcounts[i] = v - 1
        if logcounts[i] == ANS_LOG_TAB_SIZE:  # RLE symbol: repeat previous count
            rle = _var_len_uint8(br)
            same[i] = rle + 5
            i += rle + 4
            continue
        if logcounts[i] > omit_log:
            omit_log, omit_pos = logcounts[i], i
        i += 1
    if omit_pos < 0 or (omit_pos + 1 < length and logcounts[omit_pos + 1] == ANS_LOG_TAB_SIZE):
        raise JxlError("invalid ANS histogram")

    total = 0
    prev = 0
    numsame = 0
    for i in range(length):
        if same[i]:
            numsame = same[i] - 1
            prev = counts[i - 1] if i > 0 else 0
        if numsame > 0:
            counts[i] = prev
            numsame -= 1
        else:
            code = logcounts[i]
            if i == omit_pos or code < 0:
                continue
            if shift == 0 or code == 0:
                counts[i] = 1 << code
            else:
                bitcount = _population_count_precision(code, shift)
                counts[i] = (1 << code) + (br.read(bitcount) << (code - bitcount))
        total += counts[i]
    counts[omit_pos] = total_range - total
    if counts[omit_pos] <= 0:
        raise JxlError("invalid ANS histogram counts")
    return counts


class AliasTable:
    """Alias-method lookup table mapping an ANS state slot to a symbol.

    The 4096 slots are split into ``2**log_alpha_size`` equal buckets. Each
    bucket holds at most two symbols: its own symbol (below ``cutoff``) and a
    'right' symbol that overflowed from elsewhere. Lookup is O(1). This is
    InitAliasTable / AliasTable::Lookup from ans_common.
    """

    __slots__ = ("cutoff", "right", "offsets1", "freq0", "freq1", "log_entry_size", "entry_mask")

    def __init__(self, distribution: list[int], log_alpha_size: int):
        dist = list(distribution)
        while dist and dist[-1] == 0:
            dist.pop()
        if not dist:
            dist = [ANS_TAB_SIZE]
        table_size = 1 << log_alpha_size
        if len(dist) > table_size:
            raise JxlError("ANS alphabet larger than table")
        if sum(dist) != ANS_TAB_SIZE:
            raise JxlError("ANS histogram does not sum to 4096")
        entry_size = ANS_TAB_SIZE >> log_alpha_size
        self.log_entry_size = ANS_LOG_TAB_SIZE - log_alpha_size
        self.entry_mask = entry_size - 1
        cutoff = [0] * table_size
        right = [0] * table_size
        offsets1 = [0] * table_size

        single = [s for s, v in enumerate(dist) if v == ANS_TAB_SIZE]
        if single:
            # One symbol owns everything: the state never changes.
            sym = single[0]
            self.cutoff = [0] * table_size
            self.right = [sym] * table_size
            self.offsets1 = [entry_size * i for i in range(table_size)]
            self.freq0 = [0] * table_size
            self.freq1 = [ANS_TAB_SIZE] * table_size
            return

        underfull, overfull = [], []
        for i in range(table_size):
            cutoff[i] = dist[i] if i < len(dist) else 0
            if cutoff[i] > entry_size:
                overfull.append(i)
            elif cutoff[i] < entry_size:
                underfull.append(i)
        # Move excess probability from overfull buckets into underfull ones.
        while overfull:
            o = overfull.pop()
            u = underfull.pop()
            by = entry_size - cutoff[u]
            cutoff[o] -= by
            right[u] = o
            offsets1[u] = cutoff[o]
            if cutoff[o] < entry_size:
                underfull.append(o)
            elif cutoff[o] > entry_size:
                overfull.append(o)
        freq0 = [0] * table_size
        freq1 = [0] * table_size
        for i in range(table_size):
            if cutoff[i] == entry_size:
                right[i] = i
                offsets1[i] = 0
                cutoff[i] = 0
            else:
                offsets1[i] -= cutoff[i]
            freq0[i] = dist[i] if i < len(dist) else 0
            r = right[i]
            freq1[i] = dist[r] if r < len(dist) else 0
        self.cutoff, self.right, self.offsets1 = cutoff, right, offsets1
        self.freq0, self.freq1 = freq0, freq1


# ===================================================================== histograms
class EntropyCode:
    """Everything read by :func:`decode_histograms` for one stream."""

    def __init__(self):
        self.lz77_enabled = False
        self.lz77_min_symbol = 0
        self.lz77_min_length = 0
        self.lz77_length_config = HybridUintConfig(0, 0, 0)
        self.lz77_dist_cluster = 0
        self.context_map: list[int] = [0]
        self.num_clusters = 1
        self.use_prefix_code = False
        self.log_alpha_size = 5
        self.configs: list[HybridUintConfig] = []
        self.prefix_tables: list[tuple[int, list[int]]] = []
        self.alias_tables: list[AliasTable] = []
        self.degenerate_symbols: list[int] = []


def _inverse_move_to_front(values: list[int]) -> None:
    mtf = list(range(256))
    for i, idx in enumerate(values):
        v = mtf[idx]
        values[i] = v
        if idx:
            del mtf[idx]
            mtf.insert(0, v)


def decode_context_map(br: BitReader, num_contexts: int) -> list[int]:
    """Read a context -> cluster mapping (DecodeContextMap).

    Either 'simple' (fixed-width entries) or itself entropy coded, with an
    optional move-to-front transform.
    """
    if br.read(1):  # simple
        bits = br.read(2)
        cmap = [br.read(bits) for _ in range(num_contexts)]
    else:
        use_mtf = br.read(1)
        code = decode_histograms(br, 1, disallow_lz77=num_contexts <= 2)
        reader = SymbolReader(code, br)
        cmap = [reader.read(0) for _ in range(num_contexts)]
        if not reader.check_final_state():
            raise JxlError("invalid context map stream")
        if use_mtf:
            _inverse_move_to_front(cmap)
    if max(cmap) >= 256:
        raise JxlError("invalid cluster id in context map")
    num_clusters = max(cmap) + 1
    if len(set(cmap)) != num_clusters:
        raise JxlError("context map skips a cluster")
    return cmap


def decode_histograms(br: BitReader, num_contexts: int, disallow_lz77: bool = False) -> EntropyCode:
    """Read the header of an entropy-coded stream (DecodeHistograms)."""
    code = EntropyCode()
    # LZ77Params bundle
    code.lz77_enabled = br.read_bool()
    if code.lz77_enabled:
        if disallow_lz77:
            raise JxlError("LZ77 not allowed here")
        code.lz77_min_symbol = read_u32(br, Val(224), Val(512), Val(4096), BitsOffset(15, 8))
        code.lz77_min_length = read_u32(br, Val(3), Val(4), BitsOffset(2, 5), BitsOffset(8, 9))
        num_contexts += 1  # one extra context for LZ77 distances
        code.lz77_length_config = decode_uint_config(br, 8)

    code.context_map = decode_context_map(br, num_contexts) if num_contexts > 1 else [0] * num_contexts
    code.num_clusters = max(code.context_map) + 1
    code.lz77_dist_cluster = code.context_map[-1]

    code.use_prefix_code = br.read_bool()
    code.log_alpha_size = PREFIX_MAX_BITS if code.use_prefix_code else br.read(2) + 5
    code.configs = [decode_uint_config(br, code.log_alpha_size) for _ in range(code.num_clusters)]
    max_alphabet = 1 << code.log_alpha_size

    if code.use_prefix_code:
        sizes = [_var_len_uint16(br) + 1 for _ in range(code.num_clusters)]
        for size in sizes:
            if size > max_alphabet:
                raise JxlError("prefix alphabet too large")
            if size == 1:
                code.prefix_tables.append((0, [0]))  # always symbol 0, 0 bits
            else:
                code.prefix_tables.append(read_prefix_code(br, size))
    else:
        for _ in range(code.num_clusters):
            counts = read_ans_histogram(br)
            if len(counts) > max_alphabet:
                while counts and counts[-1] == 0:
                    counts.pop()
                if len(counts) > max_alphabet:
                    raise JxlError("ANS alphabet too large")
            while counts and counts[-1] == 0:
                counts.pop()
            degenerate = len(counts) - 1 if counts else 0
            if any(counts[:degenerate]):
                degenerate = -1
            code.degenerate_symbols.append(degenerate)
            code.alias_tables.append(AliasTable(counts, code.log_alpha_size))
    br.check_bounds("histograms")
    return code


# ===================================================================== reader
class SymbolReader:
    """Decodes integers from a stream described by an :class:`EntropyCode`.

    ``read(ctx)`` maps the context through the context map, decodes a token
    with the cluster's prefix code or ANS table, handles LZ77 copies, and
    turns the token into an integer with the cluster's HybridUintConfig.
    (ANSSymbolReader::ReadHybridUintClustered.)
    """

    def __init__(self, code: EntropyCode, br: BitReader, distance_multiplier: int = 0):
        self.code = code
        self.br = br
        self.cmap = code.context_map
        self.configs = code.configs
        if code.use_prefix_code:
            self.state = ANS_SIGNATURE << 16
        else:
            self.state = br.read(32)  # initial ANS state
        self.lz77 = code.lz77_enabled
        self.threshold = code.lz77_min_symbol if self.lz77 else 1 << 30
        if self.lz77:
            self.window = [0] * LZ77_WINDOW_SIZE
            self.num_decoded = 0
            self.num_to_copy = 0
            self.copy_pos = 0
            if distance_multiplier:
                self.special = [max(1, dx + distance_multiplier * dy) for dx, dy in SPECIAL_DISTANCES]
            else:
                self.special = []

    def read_symbol(self, cluster: int) -> int:
        """Decode one token from ``cluster``'s distribution."""
        br = self.br
        if self.code.use_prefix_code:
            nbits, table = self.code.prefix_tables[cluster]
            if nbits == 0:
                return table[0] >> 4
            e = table[br.peek(nbits)]
            br.consume(e & 15)
            return e >> 4
        # rANS decoding step: the low 12 bits of the state select a slot.
        t = self.code.alias_tables[cluster]
        state = self.state
        res = state & 0xFFF
        i = res >> t.log_entry_size
        pos = res & t.entry_mask
        if pos >= t.cutoff[i]:
            sym = t.right[i]
            offset = t.offsets1[i] + pos
            freq = t.freq1[i]
        else:
            sym = i
            offset = pos
            freq = t.freq0[i]
        state = freq * (state >> 12) + offset
        if state < (1 << 16):  # renormalise with 16 fresh bits
            state = (state << 16) | br.read(16)
            if state < (1 << 16):
                state = (state << 16) | br.read(16)
        self.state = state
        return sym

    def read_clustered(self, cluster: int) -> int:
        """Decode one integer given an already-mapped cluster index."""
        if self.lz77:
            if self.num_to_copy > 0:
                return self._copy_one()
            token = self.read_symbol(cluster)
            if token >= self.threshold:
                # LZ77 match: a length, then a distance from the distance context.
                length = self.code.lz77_length_config.read_value(token - self.threshold, self.br)
                self.num_to_copy = length + self.code.lz77_min_length
                dc = self.code.lz77_dist_cluster
                d_token = self.read_symbol(dc)
                distance = self.configs[dc].read_value(d_token, self.br)
                if distance < len(self.special):
                    distance = self.special[distance]
                else:
                    distance = distance + 1 - len(self.special)
                distance = min(distance, self.num_decoded, LZ77_WINDOW_SIZE)
                self.copy_pos = self.num_decoded - distance
                if distance == 0:
                    for k in range(min(self.num_to_copy, LZ77_WINDOW_SIZE)):
                        self.window[k] = 0
                return self._copy_one()
            v = self.configs[cluster].read_value(token, self.br)
            self.window[self.num_decoded & LZ77_WINDOW_MASK] = v
            self.num_decoded += 1
            return v
        token = self.read_symbol(cluster)
        return self.configs[cluster].read_value(token, self.br)

    def _copy_one(self) -> int:
        v = self.window[self.copy_pos & LZ77_WINDOW_MASK]
        self.copy_pos += 1
        self.num_to_copy -= 1
        self.window[self.num_decoded & LZ77_WINDOW_MASK] = v
        self.num_decoded += 1
        return v

    def read(self, ctx: int) -> int:
        """Decode one integer under (unclustered) context ``ctx``."""
        return self.read_clustered(self.cmap[ctx])

    def check_final_state(self) -> bool:
        """ANS streams must end in the initial 'signature' state."""
        return self.state == (ANS_SIGNATURE << 16)
