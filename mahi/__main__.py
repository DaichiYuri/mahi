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

from . import decode, JxlError
from .bitstream import BitReader
from .container import extract_codestream
from .headers import MAHI_SIGNATURE, MIXED_SIGNATURE, ImageMetadata, read_size_header
from .imageio import read_image_bytes, write_image
from .libjxl import JPEG_SIGNATURE, libjxl_size, pack_jpeg, unpack_jpeg
from .mixing import PHOTO, PHOTO1


def _cmd_encode(args) -> int:
    from .encoder import encode_with_info  # needs numpy, which decoding does not
    output = args.output or os.path.splitext(args.input)[0] + ".mahi"
    jxl = output.lower().endswith(".jxl")
    if not jxl and not output.lower().endswith(".mahi"):
        raise ValueError("the output name must end in .mahi (or .jxl for standard JPEG XL)")
    source = open(args.input, "rb").read()
    t = time.time()
    img = read_image_bytes(source)
    is_jpeg = source[:3] == b"\xff\xd8\xff"
    packed = pack_jpeg(source) if is_jpeg and not jxl and not args.pixels else None
    if packed is not None and not _pixels_may_win(img, len(packed)):
        data, how = packed, "repacked JPEG"
    else:
        data, how = encode_with_info(
            img, effort=args.effort, palette={"auto": None, "on": True, "off": False}[args.palette],
            shapes=False if args.no_shapes else None, jxl=jxl,
            libjxl=False if args.no_libjxl else None, mixing=False if args.no_mixing else None)
        how = {"mahi": "own encoder", "mixing": "context mixing", "photo": "context mixing for photos",
               "libjxl": "libjxl fallback"}[how]
        if packed is not None and len(packed) <= len(data):
            data, how = packed, "repacked JPEG"
    with open(output, "wb") as f:
        f.write(data)
    print(f"{output}: {img.width}x{img.height}, {img.num_channels} channel(s), {img.bits_per_sample}-bit: "
          f"{len(source)} -> {len(data)} bytes ({how}) in {time.time() - t:.1f}s")
    if is_jpeg and len(data) > len(source):
        print("note: this is larger than the JPEG. JPEG drops detail to get small; a lossless copy cannot")
    return 0


def _pixels_may_win(img, packed_size: int) -> bool:
    """Is coding the JPEG's pixels worth trying? Judged by a quick libjxl run."""
    probe = libjxl_size(img)
    return probe is None or probe < 1.5 * packed_size


def _cmd_decode(args) -> int:
    t = time.time()
    data = open(args.input, "rb").read()
    if args.output.lower().endswith((".jpg", ".jpeg")):
        if data[:2] != JPEG_SIGNATURE:
            raise ValueError("only a .mahi made from a JPEG can be decoded to .jpg; use .png")
        with open(args.output, "wb") as f:
            f.write(unpack_jpeg(data))
        print(f"restored the original JPEG in {time.time() - t:.1f}s")
        return 0
    img = decode(data)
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
    if data[:2] == JPEG_SIGNATURE:
        img = decode(data)
        print(f"mahi holding a repacked JPEG, {len(data)} bytes (original: {len(unpack_jpeg(data))})")
        print(f"size: {img.width}x{img.height}, {img.num_channels} channel(s)")
        return 0
    if data[:2] == MIXED_SIGNATURE:
        img = decode(data)
        kind = "photos" if data[2] >> 4 in (PHOTO1, PHOTO) else "graphics"
        print(f"mahi coded by context mixing for {kind}, {len(data)} bytes")
        print(f"size: {img.width}x{img.height}, {img.num_channels} channel(s)")
        return 0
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
        if layer and layer.stamps:
            print(f"stamps: {len(layer.stamps.sizes)} pictures used {len(layer.stamps.places)} times")
        for s in layer.shapes if layer else []:
            print(f"  {s}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mahi", description="Lossless image coding: JPEG XL plus shapes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="PNG, JPEG, PNM and other images -> .mahi")
    e.add_argument("input")
    e.add_argument("output", nargs="?", help="default: the input name with .mahi")
    e.add_argument("--effort", type=int, default=2, choices=[1, 2, 3])
    e.add_argument("--palette", default="auto", choices=["auto", "on", "off"])
    e.add_argument("--no-libjxl", action="store_true", help="never fall back to libjxl's encoder")
    e.add_argument("--pixels", action="store_true",
                   help="JPEG input: store the decoded pixels instead of repacking the JPEG")
    e.add_argument("--no-shapes", action="store_true", help="skip shape fitting (faster)")
    e.add_argument("--no-mixing", action="store_true",
                   help="skip context mixing (larger files, but fast to decode)")
    d = sub.add_parser("decode", help=".mahi or .jxl -> PNG/PGM/PPM (or the original JPEG)")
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
