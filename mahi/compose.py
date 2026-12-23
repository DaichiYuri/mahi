"""Frame composition: blending, reference frames and patches.

Ports lib/jxl/blending.cc, alpha.cc, dec_patch_dictionary.cc and the
relevant stages of the render pipeline (stage_blending.cc, stage_patches.cc).

A JPEG XL image can be built from several frames:

* each frame may cover only part of the canvas (``x0``, ``y0``, size);
* it is *blended* onto a background, which is one of four saved
  *reference frames* (or black if that slot is empty);
* a frame can be saved into a reference slot, either as decoded
  ("before colour transform") or after blending onto the canvas;
* *patches* copy rectangles out of a reference frame into the current
  frame (handy for repeated text glyphs), again with a blend mode.

As in libjxl, composition works on floating-point samples in the nominal
range [0, 1].
"""

from __future__ import annotations

from .bitstream import JxlError
from .entropy import decode_histograms, SymbolReader
from .fields import unpack_signed
from .headers import EC_ALPHA

# Patch blend modes (PatchBlendMode). Frame blend modes are mapped onto these.
P_NONE, P_REPLACE, P_ADD, P_MUL, P_BLEND_ABOVE, P_BLEND_BELOW, P_AWADD_ABOVE, P_AWADD_BELOW = range(8)
_FRAME_TO_PATCH_MODE = {0: P_REPLACE, 1: P_ADD, 2: P_BLEND_ABOVE, 3: P_AWADD_ABOVE, 4: P_MUL}


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


class Blend:
    """Blend mode, alpha channel and clamp flag for one channel group."""

    __slots__ = ("mode", "alpha", "clamp")

    def __init__(self, mode: int, alpha: int = 0, clamp: bool = False):
        self.mode = mode
        self.alpha = alpha
        self.clamp = clamp


def _uses_alpha(mode: int) -> bool:
    return mode in (P_BLEND_ABOVE, P_BLEND_BELOW, P_AWADD_ABOVE, P_AWADD_BELOW)


def blend_row(bg, fg, out, x0: int, n: int, color: Blend, ecs: list[Blend], ec_info) -> None:
    """Blend ``n`` samples starting at ``x0`` of one row (PerformBlending).

    ``bg``/``fg``/``out`` are lists of rows, one per channel (3 colour
    channels, then extra channels); ``fg`` rows are already aligned with
    ``bg`` (index ``x`` in both refers to the same pixel). ``out`` may be
    ``bg``.
    """
    if n <= 0:
        return
    xs = range(x0, x0 + n)
    has_alpha = any(e.type == EC_ALPHA for e in ec_info)
    num_ec = len(ec_info)
    tmp = [None] * (3 + num_ec)

    def alpha_blend(b, ba, f, fa, premul, clamp, same):
        res = []
        for x in xs:
            a = _clamp01(fa[x]) if clamp else fa[x]
            if same:
                res.append(1.0 - (1.0 - a) * (1.0 - ba[x]))
            elif premul:
                res.append(f[x] + b[x] * (1.0 - a))
            else:
                new_a = 1.0 - (1.0 - a) * (1.0 - ba[x])
                r = 1.0 / new_a if new_a > 0 else 0.0
                res.append((f[x] * a + b[x] * ba[x] * (1.0 - a)) * r)
        return res

    def aw_add(b, f, fa, clamp, same):
        if same:
            return [b[x] for x in xs]
        return [b[x] + f[x] * (_clamp01(fa[x]) if clamp else fa[x]) for x in xs]

    def mul(b, f, clamp):
        return [b[x] * (_clamp01(f[x]) if clamp else f[x]) for x in xs]

    for i in range(num_ec):
        e = ecs[i]
        c = 3 + i
        a = 3 + e.alpha
        premul = ec_info[e.alpha].alpha_associated if _uses_alpha(e.mode) else False
        if e.mode == P_ADD:
            tmp[c] = [bg[c][x] + fg[c][x] for x in xs]
        elif e.mode == P_BLEND_ABOVE:
            tmp[c] = alpha_blend(bg[c], bg[a], fg[c], fg[a], premul, e.clamp, c == a)
        elif e.mode == P_BLEND_BELOW:
            tmp[c] = alpha_blend(fg[c], fg[a], bg[c], bg[a], premul, e.clamp, c == a)
        elif e.mode == P_AWADD_ABOVE:
            tmp[c] = aw_add(bg[c], fg[c], fg[a], e.clamp, c == a)
        elif e.mode == P_AWADD_BELOW:
            tmp[c] = aw_add(fg[c], bg[c], bg[a], e.clamp, c == a)
        elif e.mode == P_MUL:
            tmp[c] = mul(bg[c], fg[c], e.clamp)
        elif e.mode == P_REPLACE:
            tmp[c] = [fg[c][x] for x in xs]
        else:
            tmp[c] = [bg[c][x] for x in xs]

    m = color.mode
    a = 3 + color.alpha
    if m in (P_AWADD_ABOVE, P_AWADD_BELOW) and not has_alpha:
        m = P_ADD
    if m in (P_BLEND_ABOVE, P_BLEND_BELOW) and not has_alpha:
        m = P_REPLACE
    if m == P_ADD:
        for c in range(3):
            tmp[c] = [bg[c][x] + fg[c][x] for x in xs]
    elif m in (P_BLEND_ABOVE, P_BLEND_BELOW):
        lo, hi = (bg, fg) if m == P_BLEND_ABOVE else (fg, bg)
        premul = ec_info[color.alpha].alpha_associated
        for c in range(3):
            tmp[c] = alpha_blend(lo[c], lo[a], hi[c], hi[a], premul, color.clamp, False)
        tmp[a] = alpha_blend(lo[a], lo[a], hi[a], hi[a], premul, color.clamp, True)
    elif m in (P_AWADD_ABOVE, P_AWADD_BELOW):
        lo, hi = (bg, fg) if m == P_AWADD_ABOVE else (fg, bg)
        for c in range(3):
            tmp[c] = aw_add(lo[c], hi[c], hi[a], color.clamp, False)
    elif m == P_MUL:
        for c in range(3):
            tmp[c] = mul(bg[c], fg[c], color.clamp)
    elif m == P_REPLACE:
        for c in range(3):
            tmp[c] = [fg[c][x] for x in xs]
    else:
        for c in range(3):
            tmp[c] = [bg[c][x] for x in xs]
    for c in range(3 + num_ec):
        out[c][x0:x0 + n] = tmp[c]


class ReferenceFrame:
    """A saved frame: float planes (3 colour + extra), size and origin."""

    def __init__(self, planes, w: int, h: int, x0: int = 0, y0: int = 0, before_ct: bool = False):
        self.planes = planes
        self.w = w
        self.h = h
        self.x0 = x0
        self.y0 = y0
        self.before_ct = before_ct


def blend_frame_onto_canvas(frame_planes, fw, fh_, fx0, fy0, canvas_w, canvas_h,
                            refs: list, color_info, ec_infos, ec_info) -> list:
    """Composite a (possibly cropped) frame onto a new canvas (BlendingStage).

    The canvas starts as a copy of the background reference frame (black if
    the slot is empty); the frame's rows are blended in at its origin.
    """
    def background(source, c_index):
        ref = refs[source]
        if ref is None or ref.w == 0:
            return [[0.0] * canvas_w for _ in range(canvas_h)]
        if ref.w < canvas_w or ref.h < canvas_h or ref.x0 or ref.y0:
            raise JxlError("background reference frame is a crop")
        return [r[:canvas_w] for r in ref.planes[c_index][:canvas_h]]

    nc = 3 + len(ec_info)
    canvas = [background(color_info.source, c) for c in range(3)]
    canvas += [background(ec_infos[i].source, 3 + i) for i in range(len(ec_info))]
    color = Blend(_FRAME_TO_PATCH_MODE[color_info.mode], color_info.alpha_channel, color_info.clamp)
    ecs = [Blend(_FRAME_TO_PATCH_MODE[b.mode], b.alpha_channel, b.clamp) for b in ec_infos]
    # Horizontal overlap of the frame with the canvas.
    cx0 = max(0, fx0)
    cx1 = min(canvas_w, fx0 + fw)
    if cx1 <= cx0:
        return canvas
    for fy in range(fh_):
        cy = fy0 + fy
        if not 0 <= cy < canvas_h:
            continue
        bg_rows = [canvas[c][cy] for c in range(nc)]
        # Align the frame row with canvas coordinates: fg[x] = frame[x - fx0].
        fg_rows = []
        for c in range(nc):
            src = frame_planes[c][fy]
            fg_rows.append(_ShiftedRow(src, fx0))
        blend_row(bg_rows, fg_rows, bg_rows, cx0, cx1 - cx0, color, ecs, ec_info)
    return canvas


class _ShiftedRow:
    """View of a row where index ``x`` reads ``row[x - offset]``."""

    __slots__ = ("row", "offset")

    def __init__(self, row, offset):
        self.row = row
        self.offset = offset

    def __getitem__(self, x):
        return self.row[x - self.offset]


# ===================================================================== patches
class PatchDictionary:
    """Patches parsed from LfGlobal (PatchDictionary::Decode)."""

    def __init__(self):
        self.patches = []  # (ref, rx0, ry0, w, h, x, y, [Blend per channel group])

    @staticmethod
    def read(br, frame_w: int, frame_h: int, num_ec: int, refs: list) -> "PatchDictionary":
        pd = PatchDictionary()
        code = decode_histograms(br, 10)
        r = SymbolReader(code, br)
        num_ref_patches = r.read(0)
        if num_ref_patches > 1024 + frame_w * frame_h // 4:
            raise JxlError("too many patches")
        for _ in range(num_ref_patches):
            ref = r.read(1)
            if ref >= 4 or refs[ref] is None or refs[ref].w == 0:
                raise JxlError("patch uses an empty reference frame")
            if not refs[ref].before_ct:
                raise JxlError("patches cannot use frames saved after colour transform")
            rf = refs[ref]
            rx0, ry0 = r.read(3), r.read(3)
            pw, ph = r.read(2) + 1, r.read(2) + 1
            if rx0 + pw > rf.w or ry0 + ph > rf.h:
                raise JxlError("patch outside its reference frame")
            count = r.read(7) + 1
            prev = None
            for i in range(count):
                if i == 0:
                    x, y = r.read(4), r.read(4)
                else:
                    x = prev[0] + unpack_signed(r.read(6))
                    y = prev[1] + unpack_signed(r.read(6))
                if x < 0 or y < 0 or x + pw > frame_w or y + ph > frame_h:
                    raise JxlError("invalid patch position")
                prev = (x, y)
                blends = []
                for _j in range(num_ec + 1):
                    mode = r.read(5)
                    if mode >= 8:
                        raise JxlError("invalid patch blend mode")
                    alpha = r.read(8) if _uses_alpha(mode) and num_ec > 1 else 0
                    if alpha >= max(num_ec, 1) and _uses_alpha(mode):
                        raise JxlError("invalid patch alpha channel")
                    clamp = bool(r.read(9)) if _uses_alpha(mode) or mode == P_MUL else False
                    blends.append(Blend(mode, alpha, clamp))
                pd.patches.append((ref, rx0, ry0, pw, ph, x, y, blends))
        if not r.check_final_state():
            raise JxlError("patch dictionary ANS final state mismatch")
        return pd

    def apply(self, planes, refs: list, ec_info) -> None:
        """Blend every patch into ``planes`` in index order (AddOneRow)."""
        nc = 3 + len(ec_info)
        for ref, rx0, ry0, pw, ph, x, y, blends in self.patches:
            rf = refs[ref]
            for iy in range(ph):
                rows = [planes[c][y + iy] for c in range(nc)]
                fg = [_ShiftedRow(rf.planes[c][ry0 + iy], x - rx0) for c in range(nc)]
                blend_row(rows, fg, rows, x, pw, blends[0], blends[1:], ec_info)
