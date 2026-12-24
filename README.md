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
| 1 | high 4 bits: 1 photo coder, 3 graphics coder (2: its earlier version, still read); then flags: 1 RGB, 2 has alpha, 4 all pixels grey, 8 alpha 255 everywhere |
| 1 to 4 each | width-1 and height-1, 7 bits per byte, lowest first |
| ... | the coded pixels, without channels that the flags imply |
| 4 | CRC-32 of the decoded planes, big-endian |

It holds 8-bit images only. The coded pixels are defined by `mahi/graphics.py` and
`mahi/photo.py`, which use integer arithmetic only.

A repacked JPEG is `FF 4A` followed by a JPEG XL container with JPEG reconstruction data.

Rasterising is integer only, so every decoder paints the same pixels.

## Results

Total bytes of 112 test images that were not used to choose settings, lower is better. `.mahi`
is this package's own encoder without the libjxl fallback. Every file was decoded and compared.

| Type | Images | PNG | WebP lossless | JPEG XL e10 | `.mahi` | Encode | Decode |
|---|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 245,206 | 90,348 | 106,270 | **67,267** | 10 s | 3 s |
| Charts | 14 | 160,342 | 80,644 | 71,737 | **46,490** | 9 s | 3 s |
| Cutouts | 8 | 572,716 | 361,188 | 309,418 | **280,891** | 49 s | 18 s |
| Game screenshots | 16 | 1,133,869 | 797,550 | 766,141 | **643,188** | 42 s | 15 s |
| Large icons | 10 | 399,534 | 211,738 | 183,115 | **125,099** | 43 s | 15 s |
| Small icons | 16 | 65,727 | 46,032 | 42,803 | **34,569** | 7 s | 2 s |
| Photos | 12 | 1,289,856 | 957,470 | 901,843 | **820,844** | 29 s | 14 s |
| Textures | 10 | 620,148 | 339,078 | 351,861 | **302,690** | 19 s | 8 s |
| Web pages | 12 | 663,705 | 426,640 | 397,040 | **333,283** | 34 s | 12 s |
| **All** | 112 | 5,151,103 | 3,310,688 | 3,130,228 | **2,654,321** | 25 s | 9 s |

`.mahi` is smaller than the others on every one of these images: in total 19.8% smaller than
WebP and 15.2% smaller than JPEG XL. The price is time, shown as the average per image with five
images running at once. [samples/](samples/README.md) has the details and 16 of the images.
`bench/corpus.py` measures your own.

These numbers are from commit `cb3e105`. The graphics coder has since been changed: it is 8.6%
smaller on the 33 graphics and icons used to develop it, and takes about 1.5 times as long. It
has not yet been measured on images that were not used for its development.

## Limits and next steps

* It is slow: up to 128 s to encode and 50 s to decode for these images, the largest of which has
  262,144 pixels. The other codecs are far faster.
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
