# mahi: lossless JPEG XL plus shapes and stamps

`.mahi` is an experimental lossless image format. It is the JPEG XL Modular
codestream with one addition, a layer painted before the pixels are coded:

* **shapes**: areas of equal colour, as rectangles, circles, ellipses and polygons;
* **stamps**: small pictures that repeat, such as letters, icons and tiles.

Whatever the layer gets wrong stays in the normal pixel stream, so decoding is
always exact.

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

Decoding needs only the standard library, except for repacked JPEGs (see below).

## How it works

```
pixels -> palette -> [stamps + shapes] -> MA tree -> prediction -> ANS / prefix codes
       -> RCT     ----------------------> MA tree -> prediction -> ANS / prefix codes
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
* Transform id 3, which JPEG XL leaves invalid, is the shape and stamp layer. It comes last in
  the global transform list and applies to the only pixel channel.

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

A repacked JPEG is `FF 4A` followed by a JPEG XL container with JPEG reconstruction data.
 Rasterising is integer
only (`mahi/shapes.py`), so every decoder paints the same pixels.

## Results

Bytes, from `python bench/bench.py`, on 400x300 synthetic images. The first two
columns are this package's own encoder. The file actually written is the smallest of
".mahi" and "libjxl e9" (version 0.13).

| Image | no layer | .mahi | libjxl e9 |
|---|--:|--:|--:|
| tile map (pixel art) | 8315 | **1000** | 12045 |
| antialiased text, 12 letters | 13394 | **1324** | 9692 |
| page of text, 12 letters | 15588 | **2519** | 8398 |
| dots in a grid | 1102 | **446** | 1197 |
| overlapping flat shapes | 1616 | **1459** | 1547 |
| smooth gradient | 404 | **404** | 7665 |
| line plot | 1119 | **1119** | 1154 |
| bar chart | 928 | 771 | **721** |
| UI screen | 6283 | 4174 | **3930** |
| flat shapes with 2% noise | 5018 | 4914 | **4567** |
| antialiased shapes | 17884 | 17884 | **16894** |
| transparent logo | 7002 | 7002 | **6605** |
| photo-like | 184895 | 184895 | **182665** |

The text images use few letters, which flatters stamps. On 11 real PNG icons, logos,
diagrams and screenshots with text, this encoder was smaller than libjxl e9 on 8, by up
to 32%, and within 10% on the other 3.

## Limits and next steps

* Shapes and stamps need a palette (at most 4096 colours).
* Shapes with antialiased edges gain nothing: every edge pixel is its own colour.
  Storing an edge blend per shape would help.
* Letters repeat only if they have the same size, font and pixel position. Many renderers
  place text at fractions of a pixel, which gives several versions of each letter.
* Encoding takes roughly 1 to 20 seconds for images up to 750x500, and grows with size.

## Development

```bash
pip install -e ".[test]"
python -m pytest -n 4 tests
python bench/bench.py [your.png ...]
```

`mahi/shapes.py` holds the layer format and rasteriser, `mahi/shapefit.py` and
`mahi/stampfit.py` the search, `mahi/encoder.py` the choice between candidates and
`mahi/libjxl.py` the fallback. The decoder modules come from pyjxl, whose README maps
them to the libjxl sources. The tests check that libjxl decodes the standard `.jxl`
output exactly.

BSD 3-Clause, like pyjxl and libjxl. See `LICENSE`.
