"""Entropy encoding with prefix (Huffman) codes or ANS, whichever is smaller.

The writing counterpart of :mod:`mahi.entropy` (lib/jxl/enc_ans.cc,
enc_huffman.cc, enc_context_map.cc, enc_cluster.cc). The ANS half is in
:mod:`mahi.ans_encode`.

Building the codes needs every symbol up front, so a caller that shares one set
of histograms between sections (as modular groups do) passes all streams first,
writes the header once, then writes each stream into its own section.
"""

from __future__ import annotations

import heapq

import numpy as np

from .ans_encode import AnsHistogram, write_ans_symbols
from .bitstream import BitWriter
from .entropy import HybridUintConfig, ceil_log2, floor_log2, PREFIX_MAX_BITS
from .fields import BitsOffset, Val, write_u32
from .lz77 import MIN_LENGTH, choose, distance_values, find_runs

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


# ---------------------------------------------------------------- hybrid uints
DEFAULT_CONFIG = HybridUintConfig(4, 1, 0)
_CONFIGS = [DEFAULT_CONFIG] + [HybridUintConfig(*c) for c in (
    (4, 2, 0), (4, 1, 2), (4, 2, 1), (3, 1, 0), (3, 0, 1), (2, 0, 1), (0, 0, 0), (5, 0, 0), (6, 0, 0), (8, 0, 0))]


def tokenize(v: np.ndarray, cfg: HybridUintConfig):
    """Vectorised HybridUintConfig.encode: (tokens, nbits, bits)."""
    v = np.asarray(v, dtype=np.int64)
    msb, lsb = cfg.msb_in_token, cfg.lsb_in_token
    big = v >= cfg.split_token
    x = np.where(big, v, max(1, cfg.split_token))
    n = np.frexp(x.astype(np.float64))[1].astype(np.int64) - 1
    m = x - (np.int64(1) << n)
    nbits = n - msb - lsb
    token = (cfg.split_token + ((n - cfg.split_exponent) << (msb + lsb))
             + ((m >> (n - msb)) << lsb) + (m & ((1 << lsb) - 1)))
    bits = (x >> lsb) & ((np.int64(1) << nbits) - 1)
    return np.where(big, token, v), np.where(big, nbits, 0), np.where(big, bits, 0)


# ---------------------------------------------------------------- clustering
def _xlogx(a: np.ndarray) -> np.ndarray:
    return a * np.log2(np.maximum(a, 1))


def _entropy(h: np.ndarray) -> np.ndarray:
    """Total bits to code histograms ``h`` (last axis: symbols)."""
    return _xlogx(h.sum(-1)) - _xlogx(h).sum(-1)


def _description(h: np.ndarray) -> np.ndarray:
    """Rough size of the stored histogram."""
    return 12 + 6.5 * np.count_nonzero(h, axis=-1)


def cluster_contexts(hists: np.ndarray, limit: int = 128) -> np.ndarray:
    """Group similar histograms (rows); returns the cluster of each row.

    Like libjxl's enc_cluster.cc: pick seeds that are far from the clusters so
    far, assign every context to its nearest, then merge clusters while that
    makes the total (data + descriptions) smaller.
    """
    H = hists.astype(np.float64)
    own = _entropy(H)
    sizes = H.sum(1)
    seeds = [int(sizes.argmax())]
    dist = _entropy(H + H[seeds[0]]) - own - own[seeds[0]]
    assign = np.zeros(len(H), dtype=np.int64)
    while len(seeds) < min(limit, len(H)):
        far = int(dist.argmax())
        if dist[far] < 24:
            break
        d = _entropy(H + H[far]) - own - own[far]
        closer = d < dist
        closer[far] = True
        assign[closer] = len(seeds)
        dist = np.where(closer, d, dist)
        dist[far] = 0
        seeds.append(far)
    C = np.zeros((len(seeds), H.shape[1]))
    np.add.at(C, assign, H)
    # Pairwise merging.
    cost = _entropy(C) + _description(C)
    k = len(C)
    gain = np.full((k, k), -np.inf)
    alive = np.ones(k, dtype=bool)

    def refresh(i):
        merged = C + C[i]
        g = cost + cost[i] - _entropy(merged) - _description(merged)
        g[~alive] = -np.inf
        g[i] = -np.inf
        gain[i], gain[:, i] = g, g

    for i in range(k):
        refresh(i)
    while k > 1:
        i, j = divmod(int(gain.argmax()), k)
        if gain[i, j] <= 0:
            break
        C[i] += C[j]
        cost[i] = _entropy(C[i]) + _description(C[i])
        alive[j] = False
        gain[j], gain[:, j] = -np.inf, -np.inf
        assign[assign == j] = i
        refresh(i)
    # One reassignment pass against the final clusters' code lengths.
    ids = np.unique(assign)
    total = C[ids].sum(1, keepdims=True)
    lengths = -np.log2(np.maximum(C[ids], 1e-4) / np.maximum(total, 1))
    assign = (H @ lengths.T).argmin(1)
    # Dense ids in order of first use.
    _, first, inverse = np.unique(assign, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse]


def _by_cluster(cluster: np.ndarray, val: np.ndarray, n: int) -> list[np.ndarray]:
    order = np.argsort(cluster, kind="stable")
    return np.split(val[order], np.cumsum(np.bincount(cluster, minlength=n))[:-1])


# ---------------------------------------------------------------- LZ77
LENGTH_CONFIG = HybridUintConfig(1, 0, 0)


def _write_config(bw: BitWriter, cfg: HybridUintConfig, log_alpha: int) -> None:
    bw.write(ceil_log2(log_alpha + 1), cfg.split_exponent)
    if cfg.split_exponent != log_alpha:
        bw.write(ceil_log2(cfg.split_exponent + 1), cfg.msb_in_token)
        bw.write(ceil_log2(cfg.split_exponent - cfg.msb_in_token + 1), cfg.lsb_in_token)


def _with_events(ctx, val, start, length, dist, dist_ctx: int):
    """(contexts, values, is a copy length) with copies in place of what they cover."""
    edge = np.zeros(len(val) + 1, dtype=np.int64)
    np.add.at(edge, start, 1)
    np.add.at(edge, start + length, -1)
    left = np.flatnonzero(np.cumsum(edge[:-1]) == 0)
    at = np.concatenate((left, start, start))
    order = np.lexsort((np.repeat([0, 1, 2], [len(left), len(start), len(start)]), at))
    copy = np.repeat([False, True, False], [len(left), len(start), len(start)])
    c = np.concatenate((ctx[left], ctx[start], np.full(len(start), dist_ctx)))
    v = np.concatenate((val[left], length - MIN_LENGTH, dist))
    return c[order], v[order], copy[order]


# ---------------------------------------------------------------- the encoder
class EntropyEncoder:
    """Turns (contexts, values) arrays into one entropy-coded stream.

    ``streams`` lists every symbol stream that shares the histograms. Contexts
    are clustered, each cluster gets its best hybrid-uint split, and prefix
    codes or ANS are chosen by total size. ``bits`` is the resulting size,
    known before anything is written.
    """

    def __init__(self, num_contexts: int, streams, lz77: bool = False):
        """With ``lz77``, streams have a third array that marks copy lengths, each
        followed by its distance in the last context."""
        self.num_contexts = num_contexts
        self.lz77 = lz77
        self.runs = self.covered = None  # set by with_copies
        self.streams = streams
        ctx = np.concatenate([s[0] for s in streams]).astype(np.int64)
        val = np.concatenate([s[1] for s in streams]).astype(np.int64)
        copy = np.concatenate([s[2] for s in streams]) if lz77 else np.zeros(len(val), dtype=bool)
        tok = tokenize(val, DEFAULT_CONFIG)[0]
        first = int(tok.max(initial=0)) + 1
        if lz77:
            tok[copy] = first + tokenize(val[copy], LENGTH_CONFIG)[0]
        width = int(tok.max(initial=0)) + 1
        hists = np.bincount(ctx * width + tok, minlength=num_contexts * width).reshape(num_contexts, width)
        self.cmap = cluster_contexts(hists)
        cluster = self.cmap[ctx]
        n = int(self.cmap.max()) + 1
        values, lengths = _by_cluster(cluster[~copy], val[~copy], n), _by_cluster(cluster[copy], val[copy], n)
        num_streams = sum(len(s[0]) > 0 for s in streams)
        picks = self._configs(values, limit=223 if copy.any() else 255)
        plans = [self._plan(picks, lengths, ans) for ans in (True, False)]
        costs = [plans[0][0] + 32 * num_streams, plans[1][0]]
        self.use_ans = costs[0] < costs[1]
        _, self.configs, self.codes, self.min_symbol = plans[0 if self.use_ans else 1]
        self.log_alpha_size = PREFIX_MAX_BITS
        if self.use_ans:
            size = max(len(h.freqs) for h in self.codes)
            self.log_alpha_size = max([5, ceil_log2(size)] + [c.split_exponent for c in self.configs])
        head = BitWriter()
        self.write_header(head)
        self.bits = head.bits_written + min(costs) - sum(c.header_bits for c in self.codes)

    @staticmethod
    def _configs(values: list[np.ndarray], limit: int):
        """Per cluster: (raw bits, best config, token counts). Tokens stay within ``limit``."""
        picks = []
        for v in values:
            best = None
            u, count = np.unique(v, return_counts=True)
            for cfg in _CONFIGS:
                tok, nbits, _ = tokenize(u, cfg)
                if len(tok) and tok.max() > limit:
                    continue
                counts = np.bincount(tok, count).astype(np.int64) if len(u) else np.zeros(1, np.int64)
                extra = float((nbits * count).sum())
                rough = float(_entropy(counts.astype(np.float64)) + _description(counts)) + extra
                if best is None or rough < best[0]:
                    best = (rough, extra, cfg, counts)
            picks.append(best[1:])
        return picks

    @staticmethod
    def _plan(picks, lengths: list[np.ndarray], ans: bool):
        """Codes for the picked configs: (total bits, configs, codes, first copy token)."""
        total = 0.0
        min_symbol = max([8] + [len(p[2]) for p in picks])
        configs, codes = [], []
        for (extra, cfg, counts), v in zip(picks, lengths):
            if len(v):
                tok, nbits, _ = tokenize(v, LENGTH_CONFIG)
                extra += float(nbits.sum())
                counts = np.concatenate((counts, np.zeros(min_symbol - len(counts), np.int64), np.bincount(tok)))
            counts = counts.tolist()
            code = AnsHistogram(counts) if ans else PrefixCode(counts)
            if not ans:
                bw = BitWriter()
                _write_var_len_uint16(bw, code.alphabet_size - 1)
                code.write(bw)
                code.header_bits = bw.bits_written
                code.cost = code.header_bits + sum(c * code.lengths[t] for t, c in enumerate(counts) if c)
            total += code.cost + extra
            configs.append(cfg)
            codes.append(code)
        return total, configs, codes, min_symbol

    def _token_costs(self, cluster: int, tok: np.ndarray) -> np.ndarray:
        """Bits per token; unseen ones get a high price."""
        code = self.codes[cluster]
        if self.use_ans:
            f = np.array(code.freqs, dtype=np.float64)
            table = np.where(f > 0, 12 - np.log2(np.maximum(f, 1)), 14.0)
        else:
            table = np.array(code.lengths, dtype=np.float64)
            if np.count_nonzero(table):
                table[table == 0] = 14.0
        return np.concatenate((table, [14.0]))[np.minimum(tok, len(table))]

    def value_costs(self, ctx: np.ndarray, val: np.ndarray) -> np.ndarray:
        """Bits to code each value as a literal."""
        out = np.zeros(len(val))
        cluster = self.cmap[ctx]
        for c, cfg in enumerate(self.configs):
            at = np.flatnonzero(cluster == c)
            tok, nbits, _ = tokenize(val[at], cfg)
            out[at] = self._token_costs(c, tok) + nbits
        return out

    def with_copies(self, multipliers: list[int], runs=None) -> "EntropyEncoder":
        """An encoder that also uses LZ77, or ``self`` if that is not smaller.

        ``multipliers`` holds the widest channel of each stream. ``runs`` are the
        repeats of an earlier call for the same values.
        """
        best = coder = self
        raw = self.streams
        for _ in range(2):  # prices depend on the choice, so repeat it
            costs = [coder.value_costs(c, v) for c, v in raw]
            if runs is None:
                runs = [find_runs(v, cost, m) if len(v) else () for (_, v), cost, m in zip(raw, costs, multipliers)]
            if not any(len(r) for r in runs):
                break

            def copy_cost(length, dist):
                tok, nbits, _ = tokenize(length - MIN_LENGTH, LENGTH_CONFIG)
                if not coder.lz77:
                    return 6.0 + nbits + np.where(dist < 120, 6.0, 4.0 + np.log2(dist + 1.0))
                return 5.0 + nbits + coder.value_costs(np.full(len(dist), self.num_contexts), dist)

            streams, covered = [], []
            for (ctx, val), cost, m, r in zip(raw, costs, multipliers, runs):
                start, length, dist = choose(val, cost, m, r, copy_cost)
                covered.append((start, length))
                streams.append(_with_events(ctx, val, start, length, distance_values(dist, m), self.num_contexts))
            if not any(len(c[0]) for c in covered):
                break
            coder = EntropyEncoder(self.num_contexts + 1, streams, lz77=True)
            coder.runs, coder.covered = runs, covered
            if coder.bits < best.bits:
                best = coder
            elif best is not self:
                break
        return best

    def write_header(self, bw: BitWriter) -> None:
        """Write what the decoder's ``decode_histograms`` reads."""
        bw.write_bool(self.lz77)
        if self.lz77:
            write_u32(bw, self.min_symbol, Val(224), Val(512), Val(4096), BitsOffset(15, 8))
            write_u32(bw, MIN_LENGTH, Val(3), Val(4), BitsOffset(2, 5), BitsOffset(8, 9))
            _write_config(bw, LENGTH_CONFIG, 8)
        if self.num_contexts > 1:
            write_context_map(bw, self.cmap.tolist())
        bw.write_bool(not self.use_ans)
        log_alpha = self.log_alpha_size
        if self.use_ans:
            bw.write(2, log_alpha - 5)
        for cfg in self.configs:
            _write_config(bw, cfg, log_alpha)
        if self.use_ans:
            for h in self.codes:
                bw.append(h.header)
            return
        for code in self.codes:
            _write_var_len_uint16(bw, code.alphabet_size - 1)
        for code in self.codes:
            code.write(bw)

    def write_stream(self, bw: BitWriter, index: int) -> None:
        """Write the ``index``-th of the streams given at the start."""
        self.write_symbols(bw, *self.streams[index])

    def write_symbols(self, bw: BitWriter, ctx: np.ndarray, val: np.ndarray, copy=None) -> None:
        cluster = self.cmap[ctx]
        tok, nbits, bits = (np.zeros(len(val), dtype=np.int64) for _ in range(3))
        for c, cfg in enumerate(self.configs):
            at = np.flatnonzero(cluster == c)
            tok[at], nbits[at], bits[at] = tokenize(val[at], cfg)
        if copy is not None:
            tok[copy], nbits[copy], bits[copy] = tokenize(val[copy], LENGTH_CONFIG)
            tok[copy] += self.min_symbol
        rows = zip(cluster.tolist(), tok.tolist(), nbits.tolist(), bits.tolist())
        if self.use_ans:
            for h in self.codes:
                h.build_encode_table(self.log_alpha_size)
            write_ans_symbols(bw, self.codes, list(rows))
            return
        for c, t, n, b in rows:
            code = self.codes[c]
            bw.write(code.lengths[t], code.codes[t])
            bw.write(n, b)


def write_context_map(bw: BitWriter, cmap: list[int]) -> None:
    """Write a context map (DecodeContextMap): fixed-width entries, or entropy
    coded with or without move-to-front, whichever is smallest."""
    options = []
    bits = ceil_log2(max(cmap) + 1)
    if bits <= 3:
        simple = BitWriter()
        simple.write_bool(True)
        simple.write(2, bits)
        for c in cmap:
            simple.write(bits, c)
        options.append(simple)
    if len(cmap) > 4:
        recent = list(range(256))
        moved = []
        for c in cmap:
            i = recent.index(c)
            moved.append(i)
            recent.insert(0, recent.pop(i))
        for mtf, values in ((False, cmap), (True, moved)):
            coded = BitWriter()
            coded.write_bool(False)
            coded.write_bool(mtf)
            stream = (np.zeros(len(cmap), dtype=np.int64), np.array(values))
            enc = EntropyEncoder(1, [stream])
            enc.write_header(coded)
            enc.write_symbols(coded, *stream)
            options.append(coded)
    bw.append(min(options, key=lambda o: o.bits_written))
