# mahi: lossless JPEG XL plus fitted shapes

`.mahi` is an experimental lossless image format. It is the JPEG XL Modular
codestream with one addition: areas of equal colour can be described as
rectangles, circles, ellipses and polygons. Whatever the shapes get wrong stays
in the normal pixel stream, so decoding is always exact.

It is built on [pyjxl](https://github.com/DaichiYuri/pyjxl), a pure-Python port of
libjxl's lossless mode. It is a research codec and slow.

```bash
pip install .
mahi encode photo.png              # writes photo.mahi
mahi decode photo.mahi back.png    # also reads lossless .jxl
mahi info   photo.mahi             # header and list of shapes
mahi encode photo.png photo.jxl    # standard JPEG XL, no shapes
```

Encoding needs numpy, scipy and scikit-image. Decoding needs only the standard library.

## How it works

```
pixels -> palette -> [shape layer] -> MA tree -> prediction -> ANS / prefix codes
                      ^ new                                    ^ ANS encoder is new
```

**Why after the palette.** There, "same colour" is simply "same index" in a single
channel. It is also the last point before prediction, so the pixel coder adapts to
what the shapes leave behind.

**Fitting** (`mahi/shapefit.py`)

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

The score is an estimate, so the encoder then really encodes the image without
shapes and with the layer from each round, and keeps the smallest. **Shapes never
make a file bigger.**

## File format

A `.mahi` file is a JPEG XL codestream with two differences:

* The signature is `FF 4D` instead of `FF 0A`.
* Transform id 3, which JPEG XL leaves invalid, is the shape layer. It comes last in
  the global transform list and applies to the only pixel channel.

A file without shapes is byte for byte a JPEG XL file apart from the signature, so
the format adds no overhead. JPEG XL decoders reject `.mahi` files instead of
showing a wrong picture.

| Field | Bits |
|---|---|
| value_bits, coord_bits | 5 + 5 |
| background value | value_bits |
| number of shapes | U32(Bits(4), 16+Bits(6), 80+Bits(12), 4176+Bits(16)) |
| **each shape:** kind, value | 2 + value_bits |
| same size as the previous shape of this kind (not polygons, not the first) | 1 |
| rectangle: x, y, w-1, h-1 | coord_bits each |
| circle: cx, cy, r-1 in quarter pixels | coord_bits + 2 each |
| ellipse: cx, cy, a-1, b-1 in quarter pixels, angle in 180/64 degrees | coord_bits + 2 each, 6 |
| polygon: vertices-3, box x, box y, xb, yb, then the vertices | 5, coord_bits x 2, 5 + 5, (xb + yb) each |

With the same-size flag set, the size fields are left out. Rasterising is integer
only (`mahi/shapes.py`), so every decoder paints the same pixels.

## Results

Bytes, from `python bench/bench.py`. "No shapes" is this same encoder with shape
fitting off; libjxl is version 0.13.

| 400x300 synthetic image | no shapes | .mahi | saved | libjxl e7 | libjxl e9 |
|---|--:|--:|--:|--:|--:|
| 108 dots in a grid | 2815 | **426** | 84.9% | 1434 | 1197 |
| 25 overlapping flat shapes | 2098 | **1445** | 31.1% | 1643 | 1547 |
| bar chart with labels | 1087 | 790 | 27.3% | 758 | **721** |
| flat shapes with 2% noise | 5481 | 5100 | 7.0% | 6103 | **4567** |
| page of text | 27246 | 27246 | 0% | 9817 | **8398** |
| antialiased shapes | 30849 | 30849 | 0% | 17580 | **16894** |
| photo-like | 192844 | 192844 | 0% | 185638 | **182665** |

On 11 real PNG icons, logos, diagrams and plots, shapes saved between 0% and 24%, and
libjxl e9 was smaller than `.mahi` on 9 of them.

So shapes help with flat, hard-edged graphics, above all repeated ones. They do not
help with photos, text or antialiased edges.

## Limits and next steps

* Shapes need a palette (at most 1024 colours) and no more than one pixel channel after it.
* Antialiased edges defeat the fit: every edge pixel is its own colour. Storing an
  edge blend per shape would be the most valuable extension.
* There is no LZ77 in the encoder. That is the main gap to libjxl on text.
* Repeated shapes other than by size (letters, icons) are not detected.

## Development

```bash
pip install -e ".[test]"
python -m pytest -n 4 tests
python bench/bench.py [your.png ...]
```

`mahi/shapes.py` is the format and rasteriser, `mahi/shapefit.py` the fitter,
`mahi/ans_encode.py` the ANS encoder. The other modules come from pyjxl, whose README
maps them to the libjxl sources. If `imagecodecs` is installed, the tests check that
libjxl decodes the standard `.jxl` output exactly.

BSD 3-Clause, like pyjxl and libjxl. See `LICENSE`.
