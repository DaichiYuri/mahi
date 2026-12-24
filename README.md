# mahi: lossless JPEG XL plus shapes and stamps

`.mahi` is an experimental lossless image format. It is the JPEG XL Modular
codestream with one addition, a layer painted before the pixels are coded:

* **shapes**: areas of equal colour, as rectangles, circles, ellipses and polygons;
* **stamps**: small pictures that repeat, such as letters, icons and tiles;
* **smooth shapes**: antialiased rounded rectangles, ovals and outlines in true colour.

Whatever the layer gets wrong stays in the normal pixel stream, so decoding is
always exact.

Most images are now smaller with a second kind of `.mahi` file, coded by **context mixing**:
every bit is predicted from many statistics that encoder and decoder learn alike. The
encoder tries both kinds and keeps the smaller file.

It is built on [pyjxl](https://github.com/DaichiYuri/pyjxl), a pure-Python port of
libjxl's lossless mode. It is a research codec and slow.

```bash
pip install .
mahi encode photo.png              # writes photo.mahi
mahi encode photo.jpg              # JPEG, WebP, BMP and GIF work too
mahi decode photo.mahi back.png    # also reads lossless .jxl
mahi info   photo.mahi             # header, shapes and stamps
mahi encode photo.png photo.jxl    # standard JPEG XL, no shapes or stamps
```

Decoding needs only the standard library, except that photos coded by context mixing need
NumPy and repacked JPEGs need `imagecodecs` (see below). Context-mixed files take about as
long to decode as to encode. `--no-mixing` avoids them.

## How it works

The short version. [ARCHITECTURE.md](ARCHITECTURE.md) explains every step, with pictures.

```
pixels -> [smooth shapes] -> palette -> [stamps + shapes] -> MA tree -> LZ77 -> ANS / prefix
                          -> RCT     ----------------------> MA tree -> LZ77 -> ANS / prefix
       -> libjxl, if installed
                                                     the smallest result is written
```

**Why after the palette.** There, "same colour" is simply "same index" in a single
channel. It is also the last point before prediction, so the pixel coder adapts to
what the layer leaves behind.

**Stamps** (`mahi/stampfit.py`). Letters are found by their dark cores, because
antialiased letters touch through faint pixels. Letters with equal cores share one
picture, a per-pixel majority vote. Tiles are equal blocks on an 8, 16 or 32 pixel
grid. The distinct pictures form a sheet, and each use is stored relative to the one
before it, so a row of text costs little.

**Shapes** (`mahi/shapefit.py`)

1. Start with a canvas filled with the most common value.
2. The residual is every pixel where canvas and image differ. Split it into
   connected groups of equal value.
3. For each group, largest first, fit a rectangle, circle, ellipse and polygons.
4. Paint the best one on top of or underneath the earlier shapes, if its score is
   positive.
5. Repeat on the new residual, up to 6 rounds. Pixels a shape covered by mistake
   become groups of their own and get shapes in turn.

**The score** is bits saved:

    cost(residual before) - cost(residual after) - bits(shape)

The residual cost is not a pixel count. A flat area costs the pixel coder almost
nothing however large it is; edges are what cost. So each pixel is classified by
whether its neighbours are uniform and whether it matches them, and each class is
charged its measured entropy.

The score is an estimate, so candidates are then really encoded, with and without
the layer, and the smallest is kept. **The layer never makes a file bigger.**

**Smooth shapes** (`mahi/smoothfit.py`). An edge pixel is a blend of the colours on
both sides, and the blend tells how much of the pixel the shape covers. The half-way
line gives the outline to a fraction of a pixel. The layer is painted with 16 lines per
pixel and subtracted from the colour channels first. It helps when the edges were
antialiased by area. Pictures shrunk with a sharpening filter gain little.

**Copies** (`mahi/lz77.py`). JPEG XL can repeat earlier residuals (LZ77). Repeats only
stay equal if the prediction does not adapt, so the encoder also tries coding palette
indices without prediction, chooses the copies, and learns contexts from the pixels
that are left. This is standard JPEG XL.

**The tree** (`mahi/modular/encode.py`) predicts pixels and picks their context. It is
grown over all pixels, often to hundreds of leaves, then pruned at four strengths.
Leaves with similar statistics share a histogram.

### When libjxl is better

If `imagecodecs` is installed, libjxl (effort 9) also encodes the image, and its
result is used when smaller. It is a normal lossless codestream, checked by decoding
it, and reading it does not need libjxl. `--no-libjxl` turns this off.

### JPEG files

A JPEG is small because it threw detail away. Its exact pixels, coded without loss,
take several times more room than the JPEG. So a JPEG is handled in two ways and the
smaller is kept:

1. libjxl repacks the JPEG's own data. `mahi decode x.mahi x.jpg` restores the original
   file byte for byte, and decoding to `.png` gives its pixels.
2. The JPEG is decoded to pixels, as if converted to PNG first. `--pixels` forces this.

Without `imagecodecs`, only the second is available.

## File format

A `.mahi` file is a JPEG XL codestream with two differences:

* The signature is `FF 4D` instead of `FF 0A`.
* Transform id 3, which JPEG XL leaves invalid, is a painted layer. The shape and stamp
  layer comes last in the global transform list and applies to the only pixel channel.
  The smooth layer comes first, applies to all channels, and starts with 31 in place of
  value_bits. Its fields are in `mahi/smooth.py`.

A file without the layer is byte for byte a JPEG XL file apart from the signature, so
the format adds no overhead. JPEG XL decoders reject `.mahi` files instead of
showing a wrong picture.

| Field | Bits |
|---|---|
| value_bits, coord_bits, has_stamps | 5 + 4 + 1 |
| background value | value_bits |
| number of shapes | U32(Bits(4), 16+Bits(6), 80+Bits(12), 4176+Bits(16)) |
| **each shape:** kind, value | 2 + value_bits |
| same size as the previous shape of this kind (not polygons, not the first) | 1 |
| rectangle: x, y, w-1, h-1 | coord_bits each |
| circle: cx, cy, r-1 in quarter pixels | coord_bits + 2 each |
| ellipse: cx, cy, a-1, b-1 in quarter pixels, angle in 180/64 degrees | coord_bits + 2 each, 6 |
| polygon: vertices-3, box x, box y, xb, yb, then the vertices | 5, coord_bits x 2, 5 + 5, (xb + yb) each |

With the same-size flag set, the size fields are left out.

If has_stamps is set, the shapes are followed by the number of stamps and of placements
(same U32 as above) and one entropy-coded stream: width-1 and height-1 of each stamp,
then per placement the stamp, the change of its bottom edge, and the gap after the
previous one. The pictures are stacked in a sheet, an extra meta channel at index 0
holding pixel value + 1, with 0 for transparent.

A file coded by context mixing has its own simple format:

| Bytes | Content |
|---|---|
| 2 | signature `FF 4E` |
| 1 | high 4 bits: 4 photo coder, 3 graphics coder (1 and 2: their earlier versions, still read); then flags: 1 RGB, 2 has alpha, 4 all pixels grey, 8 alpha 255 everywhere |
| 1 to 4 each | width-1 and height-1, 7 bits per byte, lowest first |
| ... | the coded pixels, without channels that the flags imply |
| 4 | CRC-32 of the decoded planes, big-endian |

It holds 8-bit images only. The coded pixels are defined by `mahi/graphics.py` and
`mahi/photo.py`, whose arithmetic is exact, so it gives the same results on every machine.

A repacked JPEG is `FF 4A` followed by a JPEG XL container with JPEG reconstruction data.

Rasterising is integer only, so every decoder paints the same pixels.

## Results

Total bytes of 114 test images that were not used to choose settings, lower is better. `.mahi`
is this package's own encoder without the libjxl fallback. Every file was decoded and compared.

| Type | Images | PNG | WebP lossless | JPEG XL e10 | `.mahi` | paq8px | paq8px smaller than `.mahi` by |
|---|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 179,155 | 68,952 | 81,547 | **47,435** | 43,553 | 8.2% |
| Charts | 14 | 172,474 | 79,068 | 70,302 | **47,384** | 42,988 | 9.3% |
| Cutouts | 8 | 853,840 | 537,254 | 474,632 | **426,192** | 386,306 | 9.4% |
| Game screenshots | 16 | 1,371,738 | 973,862 | 888,509 | **772,346** | 696,135 | 9.9% |
| Large icons | 10 | 416,034 | 221,958 | 188,224 | **116,101** | 82,787 | 28.7% |
| Small icons | 16 | 53,084 | 36,572 | 33,034 | **24,326** | 20,909 | 14.1% |
| Photos | 12 | 1,164,118 | 925,874 | 868,812 | **803,902** | 761,356 | 5.3% |
| Textures | 10 | 728,220 | 398,762 | 387,648 | **335,993** | 312,966 | 6.9% |
| Web pages | 14 | 489,364 | 255,310 | 241,708 | **184,869** | 161,254 | 12.8% |
| **All** | 114 | 5,428,027 | 3,497,612 | 3,234,416 | **2,758,548** | 2,508,254 | 9.1% |

`.mahi` is smaller than PNG, WebP and JPEG XL on every one of these images: in total 21.1% smaller
than WebP and 14.7% smaller than JPEG XL. paq8px, a much stronger general compressor, is another
9.1% smaller; `.mahi` is as small or smaller on 7 of the images.

Average time per image to encode / decode, with three images running at once on the same computer.
`.mahi` is pure Python with NumPy; the others are compiled C or C++. paq8px is v218 at level 5,
decoded and timed on two images of each type. Images of up to 256 colours were also tried with a
palette in paq8px, and its smaller result counts; the time is for that result alone.

| Type | PNG | WebP lossless | JPEG XL e10 | `.mahi` | paq8px |
|---|--:|--:|--:|--:|--:|
| App screenshots | 0.01 s / 1.1 ms | 0.57 s / 0.7 ms | 0.33 s / 6.7 ms | 7.7 s / 2.5 s | 23 s / 20 s |
| Charts | 9.5 ms / 0.9 ms | 0.63 s / 0.8 ms | 0.29 s / 6.1 ms | 4.5 s / 2.5 s | 22 s / 14 s |
| Cutouts | 0.11 s / 2.4 ms | 3.4 s / 2.0 ms | 1.7 s / 0.02 s | 60 s / 9.7 s | 44 s / 39 s |
| Game screenshots | 0.08 s / 2.3 ms | 2.8 s / 1.9 ms | 1.6 s / 0.02 s | 36 s / 11 s | 40 s / 46 s |
| Large icons | 0.08 s / 3.4 ms | 1.5 s / 2.1 ms | 2.4 s / 0.04 s | 30 s / 15 s | 104 s / 99 s |
| Small icons | 2.9 ms / 0.2 ms | 0.11 s / 0.4 ms | 0.07 s / 1.1 ms | 3.3 s / 1.7 s | 2.3 s / 2.4 s |
| Photos | 0.04 s / 1.8 ms | 2.0 s / 1.8 ms | 1.2 s / 0.02 s | 18 s / 6.4 s | 28 s / 28 s |
| Textures | 0.04 s / 1.3 ms | 2.0 s / 1.1 ms | 1.1 s / 9.7 ms | 18 s / 6.9 s | 22 s / 27 s |
| Web pages | 0.02 s / 1.5 ms | 1.2 s / 1.1 ms | 0.67 s / 0.01 s | 24 s / 7.2 s | 28 s / 22 s |
| **All** | 0.04 s / 1.6 ms | 1.5 s / 1.2 ms | 0.94 s / 0.01 s | 20 s / 6.5 s | 32 s / 33 s |

[samples/](samples/README.md) has the details, an earlier test on 112 other images, and 16 of those.
`bench/corpus.py` measures your own.

## Limits and next steps

* It is slow: up to 145 s to encode and 36 s to decode for these images, the largest of which has
  262,144 pixels. PNG, WebP and JPEG XL are far faster; paq8px is about as slow.
* Context mixing handles 8-bit images only, and skips those that would take many minutes.
* Stamps and hard-edged shapes need a palette (at most 4096 colours).
* Letters repeat only if they have the same size, font and pixel position.

## Development

```bash
pip install -e ".[test]"
python -m pytest -n 4 tests
python bench/bench.py [your.png ...]      # with and without layers
python bench/codecs.py [your.png ...]     # against PNG, WebP, AVIF, JPEG XL, ...
```

`mahi/shapes.py` holds the layer format and rasteriser, `mahi/shapefit.py` and
`mahi/stampfit.py` the search, `mahi/smooth.py` and `mahi/smoothfit.py` the same for smooth
shapes, `mahi/graphics.py` and `mahi/photo.py` the two context-mixing coders,
`mahi/graphics2.py` the reader for files of the earlier graphics coder,
`mahi/mixing.py` their file format, `mahi/encoder.py` the choice between candidates and
`mahi/libjxl.py` the fallback. The decoder modules come from pyjxl, whose README maps
them to the libjxl sources. The tests check that libjxl decodes the standard `.jxl`
output exactly.

BSD 3-Clause, like pyjxl and libjxl. See `LICENSE`.
