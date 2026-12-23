"""Command-line interface, roughly like libjxl's cjxl / djxl / jxlinfo tools.

    python -m mahi encode input.png [output.mahi] [--effort 1|2|3]
    python -m mahi decode input.mahi output.png      (reads .jxl too)
    python -m mahi info   input.mahi                 (lists the shapes)

An output name ending in .jxl writes standard JPEG XL, without shapes.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from . import decode, encode, JxlError
from .bitstream import BitReader
from .container import extract_codestream
from .headers import MAHI_SIGNATURE, ImageMetadata, read_size_header
from .imageio import read_image, write_image


def _cmd_encode(args) -> int:
    output = args.output or os.path.splitext(args.input)[0] + ".mahi"
    jxl = output.lower().endswith(".jxl")
    if not jxl and not output.lower().endswith(".mahi"):
        raise ValueError("the output name must end in .mahi (or .jxl for standard JPEG XL)")
    img = read_image(args.input)
    t = time.time()
    data = encode(img, effort=args.effort,
                  palette={"auto": None, "on": True, "off": False}[args.palette],
                  shapes=False if args.no_shapes else None, jxl=jxl)
    with open(output, "wb") as f:
        f.write(data)
    raw = img.width * img.height * img.num_channels * ((img.bits_per_sample + 7) // 8)
    print(f"{output}: {img.width}x{img.height}, {img.num_channels} channel(s), {img.bits_per_sample}-bit: "
          f"{len(data)} bytes ({8 * len(data) / (img.width * img.height):.3f} bpp, "
          f"{raw / max(1, len(data)):.2f}x) in {time.time() - t:.1f}s")
    return 0


def _cmd_decode(args) -> int:
    t = time.time()
    img = decode(open(args.input, "rb").read())
    if len(img.frames) > 1:
        # Write each animation frame to its own file: out.png -> out-000.png, ...
        stem, dot, ext = args.output.rpartition(".")
        for i, frame in enumerate(img.frames):
            write_image(f"{stem}-{i:03d}.{ext}" if dot else f"{args.output}-{i:03d}", frame)
        print(f"decoded {len(img.frames)} frames in {time.time() - t:.1f}s")
    else:
        write_image(args.output, img)
        print(f"decoded {img.width}x{img.height} in {time.time() - t:.1f}s")
    return 0


def _cmd_info(args) -> int:
    data = open(args.input, "rb").read()
    cs = extract_codestream(data)
    br = BitReader(cs, 2)
    w, h = read_size_header(br)
    m = ImageMetadata.read(br)
    kind = "mahi" if cs[:2] == MAHI_SIGNATURE else "JPEG XL"
    print(f"{kind} {'container' if cs is not data else 'codestream'}, {len(data)} bytes")
    print(f"size: {w}x{h}, orientation {m.orientation}")
    bd = m.bit_depth
    print(f"samples: {bd.bits_per_sample}-bit {'float' if bd.floating_point else 'integer'}, "
          f"{'XYB (lossy)' if m.xyb_encoded else 'original colour space'}")
    ce = m.color_encoding
    print(f"colour: {'ICC profile' if ce.want_icc else ('grey' if ce.is_gray else 'RGB')}")
    names = {0: "alpha", 1: "depth", 2: "spot colour", 3: "selection mask", 4: "black",
             5: "CFA", 6: "thermal"}
    for i, ec in enumerate(m.extra_channels):
        print(f"extra channel {i}: {names.get(ec.type, ec.type)}, {ec.bit_depth.bits_per_sample}-bit")
    if m.have_animation:
        print(f"animation: {m.animation.tps_numerator}/{m.animation.tps_denominator} ticks/s")
    if kind == "mahi":
        layer = decode(data).shape_layer
        print(f"shapes: {len(layer.shapes) if layer else 0}"
              + (f" on background {layer.background}" if layer else ""))
        for s in layer.shapes if layer else []:
            print(f"  {s}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mahi", description="Lossless image coding: JPEG XL plus shapes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="PNG/PGM/PPM -> .mahi")
    e.add_argument("input")
    e.add_argument("output", nargs="?", help="default: the input name with .mahi")
    e.add_argument("--effort", type=int, default=2, choices=[1, 2, 3])
    e.add_argument("--palette", default="auto", choices=["auto", "on", "off"])
    e.add_argument("--no-shapes", action="store_true", help="skip shape fitting (faster)")
    d = sub.add_parser("decode", help=".mahi or .jxl -> PNG/PGM/PPM")
    d.add_argument("input")
    d.add_argument("output")
    i = sub.add_parser("info", help="print header information")
    i.add_argument("input")
    args = ap.parse_args(argv)
    try:
        return {"encode": _cmd_encode, "decode": _cmd_decode, "info": _cmd_info}[args.cmd](args)
    except (JxlError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
