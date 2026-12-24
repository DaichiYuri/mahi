"""ANS histograms and symbol coding, encoder side (lib/jxl/enc_ans.cc, simplified).

Prefix codes cannot spend less than one bit on a symbol unless a context only
ever holds one symbol. Flat areas are almost, but not exactly, one symbol, so
they need ANS: a symbol with probability 4095/4096 costs 0.0004 bits.
"""

from __future__ import annotations

import math

from .bitstream import BitWriter
from .entropy import (ANS_LOG_TAB_SIZE, ANS_SIGNATURE, ANS_TAB_SIZE, AliasTable, _LOGCOUNT_HUFF,
                      _population_count_precision, floor_log2)

_MAX_LOGCOUNT = ANS_LOG_TAB_SIZE - 1
_MIN_RUN = 4  # shortest run of equal counts the format can express
_SHIFTS = (0, 2, 4, 6, 8, 10, 12)  # count precisions tried for each histogram

# logcount -> (nbits, code): the inverse of the decoder's 7-bit lookup table.
_LOGCOUNT_CODE = {}
for _peek, (_n, _v) in enumerate(_LOGCOUNT_HUFF):
    _LOGCOUNT_CODE.setdefault(_v - 1, (_n, _peek & ((1 << _n) - 1)))


def _write_var_len_uint8(bw: BitWriter, v: int) -> None:
    if v == 0:
        bw.write(1, 0)
        return
    n = floor_log2(v)
    bw.write(1, 1)
    bw.write(3, n)
    bw.write(n, v - (1 << n))


def _round_count(c: int, shift: int) -> int:
    """Nearest count that ``shift`` can represent (never 0)."""
    log = floor_log2(c)
    drop = log - (_population_count_precision(log, shift) if shift else 0)
    return max(1, ((c + ((1 << drop) >> 1)) >> drop) << drop)


def _general_histogram(counts: list[int], total: int, shift: int):
    """Normalise to 4096 with ``shift`` precision: (freqs, logcounts, omit) or None."""
    omit = max(range(len(counts)), key=lambda i: (counts[i], -i))
    freqs = [0 if not c else min(1 << _MAX_LOGCOUNT, _round_count(max(1, round(c * ANS_TAB_SIZE / total)), shift))
             for c in counts]
    freqs[omit] = 0
    freqs[omit] = ANS_TAB_SIZE - sum(freqs)
    if freqs[omit] <= 0:
        return None
    logs = [floor_log2(f) if f else -1 for f in freqs]
    # The decoder takes the first largest logcount as the implied symbol.
    need = max([logs[omit]] + [l + 1 for l in logs[:omit]] + logs[omit + 1:])
    if need > _MAX_LOGCOUNT:
        return None
    logs[omit] = need
    return freqs, logs, omit


def _write_general(bw: BitWriter, freqs, logs, omit: int, shift: int) -> None:
    bw.write(2, 0)  # not simple, not flat
    log = floor_log2(shift + 1)
    for _ in range(log):
        bw.write(1, 1)
    if log < floor_log2(ANS_LOG_TAB_SIZE + 1):
        bw.write(1, 0)
    bw.write(log, shift + 1 - (1 << log))
    _write_var_len_uint8(bw, len(freqs) - 3)

    def extra(l: int) -> int:
        return _population_count_precision(l, shift) if shift and l > 0 else 0

    spelled = []  # positions with a count of their own
    i = 0
    while i < len(freqs):
        run = _repeats(freqs, i, omit)
        if run >= _MIN_RUN:
            r = run - _MIN_RUN
            code = _LOGCOUNT_CODE[ANS_LOG_TAB_SIZE]
            price = code[0] + (4 + floor_log2(r) if r else 1)
            if price < sum(_LOGCOUNT_CODE[l][0] + extra(l) for l in logs[i:i + run]):
                bw.write(*code)
                _write_var_len_uint8(bw, r)
                i += run
                continue
        bw.write(*_LOGCOUNT_CODE[logs[i]])
        if i != omit:
            spelled.append(i)
        i += 1
    for i in spelled:
        bits = extra(logs[i])
        if bits:
            bw.write(bits, (freqs[i] - (1 << logs[i])) >> (logs[i] - bits))


def _repeats(freqs, i: int, omit: int) -> int:
    """How many counts from ``i`` on equal the one before (0 before the first).

    The implied count is not known yet when the decoder expands runs, so no run
    includes it or starts right after it.
    """
    if i - 1 == omit:
        return 0
    before = freqs[i - 1] if i else 0
    end = i
    while end < len(freqs) and end != omit and freqs[end] == before and end - i < _MIN_RUN + 255:
        end += 1
    return end - i


class AnsHistogram:
    """One cluster's frequency table: its description, cost and encode table."""

    def __init__(self, counts: list[int]):
        self.log_alpha_size = 0  # of the encode table, once built
        self.header = BitWriter()
        used = [i for i, c in enumerate(counts) if c]
        total = sum(counts)
        self.cost = 0.0
        if len(used) <= 1:
            sym = used[0] if used else 0
            self.freqs = [0] * sym + [ANS_TAB_SIZE]
            self.header.write(2, 1)  # simple, one symbol
            _write_var_len_uint8(self.header, sym)
            self.cost = self.header.bits_written
            return
        options = []
        if len(used) == 2:
            a, b = used
            fa = min(ANS_TAB_SIZE - 1, max(1, round(counts[a] * ANS_TAB_SIZE / total)))
            freqs = [0] * (b + 1)
            freqs[a], freqs[b] = fa, ANS_TAB_SIZE - fa
            bw = BitWriter()
            bw.write(2, 3)  # simple, two symbols
            _write_var_len_uint8(bw, a)
            _write_var_len_uint8(bw, b)
            bw.write(ANS_LOG_TAB_SIZE, fa)
            options.append((freqs, bw))
        padded = counts + [0] * (3 - len(counts))
        for shift in _SHIFTS:
            h = _general_histogram(padded, total, shift)
            if h is not None:
                bw = BitWriter()
                _write_general(bw, *h, shift)
                options.append((h[0], bw))
        n = len(counts)  # flat histogram: always representable
        base, rem = divmod(ANS_TAB_SIZE, n)
        bw = BitWriter()
        bw.write(2, 2)
        _write_var_len_uint8(bw, n - 1)
        options.append(([base + (i < rem) for i in range(n)], bw))

        def cost(opt):
            freqs, bw = opt
            return bw.bits_written + sum(counts[i] * (ANS_LOG_TAB_SIZE - math.log2(freqs[i])) for i in used)

        best = min(options, key=cost)
        self.freqs, self.header = best
        self.cost = cost(best)

    @property
    def header_bits(self) -> int:
        return self.header.bits_written

    def build_encode_table(self, log_alpha_size: int) -> None:
        """slots[sym][offset] = the 12-bit state slot the decoder maps back."""
        if self.log_alpha_size == log_alpha_size:
            return
        self.log_alpha_size = log_alpha_size
        t = AliasTable(self.freqs, log_alpha_size)
        self.slots = [[0] * f for f in self.freqs]
        for res in range(ANS_TAB_SIZE):
            i, pos = res >> t.log_entry_size, res & t.entry_mask
            if pos >= t.cutoff[i]:
                self.slots[t.right[i]][t.offsets1[i] + pos] = res
            else:
                self.slots[i][pos] = res


def write_ans_symbols(bw: BitWriter, hists: list[AnsHistogram],
                      symbols: list[tuple[int, int, int, int]]) -> None:
    """Write (histogram index, token, nbits, bits) tuples as one ANS stream.

    ANS is last-in first-out: code backwards, then emit the chunks forwards.
    """
    if not symbols:  # the decoder does not open a stream with no channels
        return
    state = ANS_SIGNATURE << 16
    chunks = []
    freqs, slots = [h.freqs for h in hists], [h.slots for h in hists]
    for hist, token, nbits, bits in reversed(symbols):
        if nbits:
            chunks.append((nbits, bits))
        f = freqs[hist][token]
        if (state >> (32 - ANS_LOG_TAB_SIZE)) >= f:
            chunks.append((16, state & 0xFFFF))
            state >>= 16
        q, r = divmod(state, f)
        state = (q << ANS_LOG_TAB_SIZE) | slots[hist][token][r]
    bw.write(32, state)
    for nbits, bits in reversed(chunks):
        bw.write(nbits, bits)
