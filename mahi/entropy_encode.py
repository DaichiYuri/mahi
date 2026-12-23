"""Entropy encoding with prefix (Huffman) codes or ANS, whichever is smaller.

The writing counterpart of :mod:`mahi.entropy` (lib/jxl/enc_ans.cc,
enc_huffman.cc, enc_context_map.cc). The ANS half is in
:mod:`mahi.ans_encode`.

Usage::

    enc = EntropyEncoder(num_contexts)
    enc.add(ctx, value) ...         # collect all symbols of the stream(s)
    enc.write_header(bw)            # histograms etc.
    enc.write_symbols(bw, tokens)   # the symbols themselves

Building the codes needs every symbol up front, so a caller that shares
one set of histograms between several sections (as modular groups do)
collects all symbols first, writes the header once, then writes each
section's symbols into its own section.
"""

from __future__ import annotations

import heapq

from .ans_encode import AnsHistogram, write_ans_symbols
from .bitstream import BitWriter
from .entropy import HybridUintConfig, ceil_log2, floor_log2, PREFIX_MAX_BITS

_CODE_LENGTH_CODE_ORDER = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15]
# How to write each code-length-code length 0..5 with the static code:
# (nbits, value) such that the decoder's 4-bit peek table maps it back.
_CLCL_STATIC = {0: (2, 0), 1: (4, 7), 2: (3, 3), 3: (2, 2), 4: (2, 1), 5: (4, 15)}


def huffman_code_lengths(counts: list[int], max_len: int) -> list[int]:
    """Optimal prefix code lengths, limited to ``max_len`` bits.

    Standard Huffman construction with a heap. If the longest code is too
    long, the counts are flattened (halved, keeping them >= 1) and the
    tree is rebuilt; this is simple and close to optimal in practice.
    """
    n = len(counts)
    lengths = [0] * n
    used = [i for i in range(n) if counts[i] > 0]
    if len(used) == 0:
        return lengths
    if len(used) == 1:
        lengths[used[0]] = 1
        return lengths
    work = [counts[i] for i in range(n)]
    while True:
        heap = [(work[i], i, None) for i in used]
        heapq.heapify(heap)
        uid = n
        parent = {}
        while len(heap) > 1:
            c1, i1, _ = heapq.heappop(heap)
            c2, i2, _ = heapq.heappop(heap)
            parent[i1] = uid
            parent[i2] = uid
            heapq.heappush(heap, (c1 + c2, uid, None))
            uid += 1
        root = heap[0][1]
        depth = {root: 0}

        def get_depth(node):
            chain = []
            while node not in depth:
                chain.append(node)
                node = parent[node]
            d = depth[node]
            for c in reversed(chain):
                d += 1
                depth[c] = d
            return depth[chain[0]] if chain else d

        for i in used:
            lengths[i] = get_depth(i)
        if max(lengths) <= max_len:
            return lengths
        work = [(c + 1) >> 1 if c else 0 for c in work]
        for i in used:
            work[i] = max(work[i], 1)


def canonical_codes(lengths: list[int]) -> list[int]:
    """Bit-reversed canonical codes, ready for an LSB-first bit writer."""
    codes = [0] * len(lengths)
    code = 0
    prev_len = 0
    for length, sym in sorted((l, s) for s, l in enumerate(lengths) if l):
        code <<= (length - prev_len)
        prev_len = length
        codes[sym] = int(format(code, f"0{length}b")[::-1], 2)
        code += 1
    return codes


def _write_var_len_uint16(bw: BitWriter, v: int) -> None:
    if v == 0:
        bw.write(1, 0)
    else:
        n = floor_log2(v)
        bw.write(1, 1)
        bw.write(4, n)
        bw.write(n, v - (1 << n))


class PrefixCode:
    """One histogram's prefix code: lengths, codes, and how to write it."""

    def __init__(self, counts: list[int]):
        alphabet = len(counts)
        while alphabet > 1 and counts[alphabet - 1] == 0:
            alphabet -= 1
        self.alphabet_size = max(alphabet, 1)
        counts = counts[:self.alphabet_size]
        used = [s for s in range(self.alphabet_size) if counts[s]]
        self.lengths = [0] * self.alphabet_size
        self.simple_symbols = None
        if self.alphabet_size == 1:
            # Alphabet of one symbol (0): the decoder reads no code at all.
            self.codes = [0]
            self.lengths = [0]
            return
        if len(used) <= 4:
            # "Simple" code: list the symbols explicitly. The decoder assigns
            # lengths by position, so order them by decreasing frequency.
            used.sort(key=lambda s: -counts[s])
            if len(used) == 1:
                self.lengths[used[0]] = 0
                lens = {used[0]: 0}
                self.tree_select = False
            elif len(used) == 2:
                lens = {used[0]: 1, used[1]: 1}
                self.tree_select = False
            elif len(used) == 3:
                lens = {used[0]: 1, used[1]: 2, used[2]: 2}
                self.tree_select = False
            else:
                hl = huffman_code_lengths([counts[s] for s in used], 3)
                self.tree_select = sorted(hl) == [1, 2, 3, 3]
                if self.tree_select:
                    lens = {used[0]: 1, used[1]: 2, used[2]: 3, used[3]: 3}
                else:
                    lens = {s: 2 for s in used}
            for s, l in lens.items():
                self.lengths[s] = l
            self.simple_symbols = used
            self.codes = canonical_codes(self.lengths) if len(used) > 1 else [0] * self.alphabet_size
            return
        self.lengths = huffman_code_lengths(counts, PREFIX_MAX_BITS)
        self.codes = canonical_codes(self.lengths)

    def write(self, bw: BitWriter) -> None:
        """Write the code description (the decoder's read_prefix_code)."""
        if self.alphabet_size == 1:
            return
        if self.simple_symbols is not None:
            bw.write(2, 1)  # simple code
            syms = self.simple_symbols
            max_bits = floor_log2(self.alphabet_size - 1) + 1
            bw.write(2, len(syms) - 1)
            for s in syms:
                bw.write(max_bits, s)
            if len(syms) == 4:
                bw.write_bool(self.tree_select)
            return
        # Complex code: code lengths, coded with a code-length code.
        seq = self._length_sequence()
        cl_counts = [0] * 18
        for sym, _ in seq:
            cl_counts[sym] += 1
        cl_lengths = huffman_code_lengths(cl_counts, 5)
        nonzero = [s for s in range(18) if cl_lengths[s]]
        bw.write(2, 0)  # no skipped code-length-code entries
        if len(nonzero) == 1:
            # A single code-length symbol is a 0-bit code; the decoder then
            # reads all 18 entries because the code never becomes complete.
            cl_lengths = [0] * 18
            cl_lengths[nonzero[0]] = 1
            for i in range(18):
                n, v = _CLCL_STATIC[cl_lengths[_CODE_LENGTH_CODE_ORDER[i]]]
                bw.write(n, v)
            cl_codes = [0] * 18
            cl_bits = [0] * 18
        else:
            last = max(i for i in range(18) if cl_lengths[_CODE_LENGTH_CODE_ORDER[i]])
            for i in range(last + 1):
                n, v = _CLCL_STATIC[cl_lengths[_CODE_LENGTH_CODE_ORDER[i]]]
                bw.write(n, v)
            cl_codes = canonical_codes(cl_lengths)
            cl_bits = cl_lengths
        for sym, extra in seq:
            bw.write(cl_bits[sym], cl_codes[sym])
            if sym == 17:
                bw.write(3, extra)

    def _length_sequence(self) -> list[tuple[int, int]]:
        """Code lengths as code-length symbols, zero runs as symbol 17.

        Only lengths up to the last non-zero one are sent: the decoder
        stops once the code is complete. Two 17s in a row would combine
        multiplicatively, so long runs are broken with a literal zero.
        """
        lengths = self.lengths
        last = max(i for i, l in enumerate(lengths) if l)
        seq = []
        i = 0
        while i <= last:
            if lengths[i] != 0:
                seq.append((lengths[i], 0))
                i += 1
                continue
            run = 0
            while i + run <= last and lengths[i + run] == 0:
                run += 1
            while run > 0:
                if run >= 3:
                    k = min(run, 10)
                    seq.append((17, k - 3))
                    run -= k
                    i += k
                    if run > 0:
                        seq.append((0, 0))
                        run -= 1
                        i += 1
                else:
                    seq.append((0, 0))
                    run -= 1
                    i += 1
        return seq


class EntropyEncoder:
    """Collects (context, value) symbols and writes an entropy-coded stream.

    ``num_streams`` is how many separate symbol streams will share the
    histograms: each ANS stream costs 32 bits for its state, which decides
    between ANS and prefix codes for short data.

    No context clustering is done beyond merging empty contexts, and LZ77
    is not used.
    """

    def __init__(self, num_contexts: int, config: HybridUintConfig | None = None,
                 num_streams: int = 1):
        self.num_contexts = num_contexts
        self.num_streams = num_streams
        self.use_ans = False
        self.config = config or HybridUintConfig(4, 1, 0)
        self.counts = [dict() for _ in range(num_contexts)]
        self.codes: list[PrefixCode] = []
        self.cmap: list[int] = []

    def add(self, ctx: int, value: int) -> None:
        token = self.config.encode(value)[0]
        c = self.counts[ctx]
        c[token] = c.get(token, 0) + 1

    def add_all(self, symbols) -> None:
        for ctx, value in symbols:
            self.add(ctx, value)

    def _build(self) -> None:
        # Contexts that were never used share cluster 0 with the first context.
        # (Cluster ids must be dense: 0..k-1 all used.)
        self.cmap = [0] * self.num_contexts
        clusters = []
        for ctx in range(self.num_contexts):
            if self.counts[ctx] or ctx == 0:
                self.cmap[ctx] = len(clusters)
                clusters.append(self.counts[ctx])
            else:
                self.cmap[ctx] = 0
        if len(clusters) > 256:
            raise ValueError("too many entropy contexts")
        self.codes = []
        all_counts = []
        for hist in clusters:
            size = max(hist) + 1 if hist else 1
            counts = [0] * size
            for t, c in hist.items():
                counts[t] = c
            self.codes.append(PrefixCode(counts))
            all_counts.append(counts)
        self._choose_coder(all_counts)

    def _choose_coder(self, all_counts: list[list[int]]) -> None:
        size = max(len(c) for c in all_counts)
        if size > 256:  # beyond the largest ANS alphabet
            return
        prefix_bits = 0
        for code, counts in zip(self.codes, all_counts):
            bw = BitWriter()
            _write_var_len_uint16(bw, code.alphabet_size - 1)
            code.write(bw)
            prefix_bits += bw.bits_written + sum(c * code.lengths[t] for t, c in enumerate(counts) if c)
        hists = [AnsHistogram(c) for c in all_counts]
        ans_bits = 2 + 32 * self.num_streams + sum(h.cost for h in hists)
        if ans_bits < prefix_bits:
            self.use_ans = True
            self.log_alpha_size = max(5, ceil_log2(size))
            for h in hists:
                h.build_encode_table(self.log_alpha_size)
            self.hists = hists

    def write_header(self, bw: BitWriter) -> None:
        """Write what the decoder's ``decode_histograms`` reads."""
        self._build()
        bw.write_bool(False)  # LZ77 disabled
        if self.num_contexts > 1:
            write_context_map(bw, self.cmap)
        bw.write_bool(not self.use_ans)
        log_alpha = PREFIX_MAX_BITS
        if self.use_ans:
            log_alpha = self.log_alpha_size
            bw.write(2, log_alpha - 5)
        cfg = self.config
        for _ in self.codes:  # one HybridUintConfig per cluster
            bw.write(ceil_log2(log_alpha + 1), cfg.split_exponent)
            if cfg.split_exponent != log_alpha:
                bw.write(ceil_log2(cfg.split_exponent + 1), cfg.msb_in_token)
                bw.write(ceil_log2(cfg.split_exponent - cfg.msb_in_token + 1), cfg.lsb_in_token)
        if self.use_ans:
            for h in self.hists:
                bw.append(h.header)
            return
        for code in self.codes:
            _write_var_len_uint16(bw, code.alphabet_size - 1)
        for code in self.codes:
            code.write(bw)

    def write_symbols(self, bw: BitWriter, symbols) -> None:
        """Write (context, value) pairs (header must have been written)."""
        cfg_encode = self.config.encode
        cmap = self.cmap
        if self.use_ans:
            hists = self.hists
            write_ans_symbols(bw, [(hists[cmap[ctx]], *cfg_encode(value)) for ctx, value in symbols])
            return
        codes = self.codes
        for ctx, value in symbols:
            token, nbits, bits = cfg_encode(value)
            code = codes[cmap[ctx]]
            bw.write(code.lengths[token], code.codes[token])
            bw.write(nbits, bits)


def write_context_map(bw: BitWriter, cmap: list[int]) -> None:
    """Write a context map (DecodeContextMap): 'simple' if it fits in 3 bits
    per entry, otherwise entropy coded with its own one-context stream."""
    num_clusters = max(cmap) + 1
    if num_clusters <= 8:
        bits = ceil_log2(num_clusters)
        bw.write_bool(True)  # simple
        bw.write(2, bits)
        for c in cmap:
            bw.write(bits, c)
        return
    bw.write_bool(False)  # not simple
    bw.write_bool(False)  # no move-to-front
    enc = EntropyEncoder(1, HybridUintConfig(4, 1, 0))
    syms = [(0, c) for c in cmap]
    enc.add_all(syms)
    enc.write_header(bw)
    enc.write_symbols(bw, syms)
