"""Sizes of many images with .mahi and other codecs, one CSV row per image.

    python bench/corpus.py FOLDER OUT.csv [--jobs 5] [--no-mahi]

Rows are written as they finish, and images already in OUT.csv are skipped, so a run
can be stopped and continued. Every .mahi file is decoded and compared. "seconds" is the
time to encode. ../mahi-corpus/scripts/build.py makes the folders used in the README.
"""

import argparse
import csv
import glob
import importlib.util
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per core already

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
from bench import mahi  # noqa: E402

# "codecs" is also a standard module, so load ours by path.
_spec = importlib.util.spec_from_file_location("bench_codecs", os.path.join(os.path.dirname(__file__), "codecs.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_codecs, _pil = _module._codecs, _module._pil

CODECS = ["PNG", "WebP", "JXL e7", "JXL e9", "JXL e10"]


def run(path, with_mahi):
    im = Image.open(path)
    img = bench.to_image(im)
    a = np.array(img.planes, dtype=np.uint8).transpose(1, 2, 0)
    a = np.ascontiguousarray(a[..., 0] if a.shape[2] == 1 else a)
    im = Image.fromarray(a)
    row = {"image": os.path.basename(path), "width": im.width, "height": im.height}
    row["JPG q95"] = len(_pil(im.convert("L" if im.mode == "L" else "RGB"), "JPEG", quality=95, optimize=True))
    codecs = _codecs(im, a)
    for name in CODECS:
        encode, decode = codecs[name]
        data = encode()
        if not np.array_equal(np.asarray(decode(data)).reshape(a.shape), a):
            raise AssertionError(f"{path}: {name} is not lossless")
        row[name] = len(data)
    if with_mahi:
        t = time.time()
        data = mahi.encode(img, libjxl=False)
        row["seconds"] = round(time.time() - t, 1)
        t = time.time()
        if mahi.decode(data).planes != img.planes:
            raise AssertionError(f"{path}: .mahi is not lossless")
        row["decode seconds"] = round(time.time() - t, 1)
        row[".mahi"] = len(data)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no-mahi", action="store_true")
    args = ap.parse_args()
    fields = ["image", "width", "height", "JPG q95", *CODECS, ".mahi", "seconds", "decode seconds"]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            done = {r["image"] for r in csv.DictReader(f)}
    paths = [p for p in glob.glob(os.path.join(args.folder, "*.png")) if os.path.basename(p) not in done]
    paths.sort(key=lambda p: -os.path.getsize(p))  # the slow ones first
    with open(args.out, "a", newline="") as f, ProcessPoolExecutor(args.jobs) as ex:
        w = csv.DictWriter(f, fields)
        if not done:
            w.writeheader()
        for r in as_completed([ex.submit(run, p, not args.no_mahi) for p in paths]):
            w.writerow(r.result())
            f.flush()


if __name__ == "__main__":
    main()
