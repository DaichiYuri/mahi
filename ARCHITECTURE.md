# How .mahi works

This document explains the compression algorithm from the pixels to the last bit. The
[README](README.md) covers usage and results.

1. [The idea](#1-the-idea)
2. [The pipeline](#2-the-pipeline)
3. [Colour: palette or RCT](#3-colour-palette-or-rct)
4. [The hard layer: shapes and stamps](#4-the-hard-layer-shapes-and-stamps)
5. [The smooth layer](#5-the-smooth-layer)
6. [Prediction and contexts](#6-prediction-and-contexts)
7. [Copies](#7-copies)
8. [Entropy coding](#8-entropy-coding)
9. [How the encoder decides](#9-how-the-encoder-decides)
10. [The file](#10-the-file)
11. [Context mixing](#11-context-mixing)
12. [Decoding](#12-decoding)
13. [JPEG input and libjxl](#13-jpeg-input-and-libjxl)
14. [Where it is weak](#14-where-it-is-weak)
15. [Code map](#15-code-map)

## 1. The idea

Lossless image codecs guess each pixel from its neighbours and store how wrong the guess
was. That works well for photos. In a drawing or a screenshot, though, the costly pixels
are the edges, and a circle's edge is paid for on every row it crosses, although the
whole circle is just a centre and a radius.

`.mahi` is JPEG XL's lossless mode (called *Modular*) plus one step. Before the pixels
are coded, the file may describe a **painted layer** made of shapes and repeated small
pictures. The encoder subtracts it, and the decoder paints it again and adds it back:

    encoder:  residual = image - painted layer
    decoder:  image    = residual + painted layer

Two properties follow:

* **It is always exact.** The layer is only a guess. Anything it gets wrong stays in the
  residual, which is coded without loss.
* **It is optional.** The encoder also measures the image without a layer and keeps the
  smaller result.

Encoder and decoder must paint identical pixels on every machine, so all painting uses
integer arithmetic only.

## 2. The pipeline

```mermaid
flowchart TD
    P[Pixels] --> S["Smooth layer (optional)<br>antialiased shapes, all colour channels"]
    S --> C{Few colours?}
    C -->|yes| PAL["Palette<br>one channel of colour numbers"]
    C -->|no| RCT["RCT<br>three less similar channels"]
    PAL --> H["Hard layer (optional)<br>shapes and stamps"]
    H --> T["MA tree<br>predict each value, pick its context"]
    RCT --> T
    T --> L["LZ77<br>copy earlier values (optional)"]
    L --> E["Entropy coder<br>ANS or prefix codes"]
    E --> F[.mahi file]
```

The two layers are what `.mahi` adds. Everything else is standard JPEG XL, though the
encoder that uses it is this project's own. With "few colours" both paths are often
tried; [section 9](#9-how-the-encoder-decides) explains the choice.

The layers sit in different places for a reason:

* The **hard layer** comes after the palette. There, "same colour" is simply "same
  number" in a single channel, so a shape needs one value and not three or four.
* The **smooth layer** comes before it. A half-covered edge pixel is a mix of two
  colours, and mixing only makes sense on real colours, not on palette numbers.

## 3. Colour: palette or RCT

**Palette.** The distinct colours are listed once, in a small extra channel, and each
pixel becomes the number of its colour. Colours are sorted by the sum of their channels,
roughly by brightness, so that similar colours get nearby numbers and can still be
predicted from each other. The encoder considers a palette up to 4096 colours, and at
most one per 8 pixels.

**RCT** (reversible colour transform). Red, green and blue rise and fall together, so
storing them separately repeats information. An RCT stores differences instead, such as
green, red - green and blue - green, or the YCoCg-R form. The encoder estimates 37
variants on the central 256x256 pixels and takes the cheapest.

Code: [`mahi/modular/forward.py`](mahi/modular/forward.py).

## 4. The hard layer: shapes and stamps

This layer has a background value, then shapes from bottom to top, then stamps on top of
them. It works on the palette numbers, or directly on a grey image.

### Shapes

![An image of flat shapes, the layer painted for it, and the pixels that remain](docs/images/shapes.png)

*The layer does not have to be complete. Here the encoder stored 16 shapes and left the
crowded area to the pixel coder, because more shapes would have cost more than they
saved.*

There are four kinds:

| Kind | Stored as | Accuracy |
|---|---|---|
| rectangle | corner, width, height | 1 pixel |
| circle | centre, radius | 1/4 pixel |
| ellipse | centre, two half-axes, angle | 1/4 pixel, 180/64 degrees |
| polygon | 3 to 34 corners | 1 pixel |

The search ([`mahi/shapefit.py`](mahi/shapefit.py)) goes in rounds:

1. Start with a canvas filled with the most common value.
2. Mark every pixel where canvas and image differ, and split those into connected groups
   of one value.
3. For each group, largest first, propose shapes: its bounding box, circles from its area
   and from its outline, an ellipse from the spread of its pixels, and polygons at six
   accuracies. Round shapes and small polygons are then nudged while the number of wrong
   pixels falls.
4. Score each proposal both on top of the earlier shapes and underneath them. Underneath
   is how a partly hidden circle can still be stored as a whole circle.
5. Paint the best one if its score is positive.
6. Start again from step 2, up to 6 rounds. Pixels that a shape covered by mistake are now
   groups of their own and may get shapes too.

### The score

A shape is painted if it saves more bits than it takes to store:

    score = cost(residual before) - cost(residual after) - bits(shape)

The cost is not the number of wrong pixels. A large flat area is almost free for the
pixel coder, however wrong it is, because every pixel equals its neighbour. So each pixel
is put in one of four classes:

| Neighbours | The pixel | Meaning |
|---|---|---|
| all equal | matches them | flat area, nearly free |
| all equal | differs | an edge starts, expensive |
| differ | matches the left or upper one | along an edge, cheap |
| differ | matches neither | expensive |

Each class is charged its entropy, measured on the current residual at the start of the
round. Only a window around the shape has to be recomputed, which keeps this affordable
in Python.

### Stamps

![A page of text, the letters stored as stamps, and the pixels that remain](docs/images/stamps.png)

*16 stamps, used 876 times, replace almost the whole page. The file is 2,164 bytes. The
same encoder without layers needs 8,361.*

A stamp is a small picture, up to 64x64 pixels, that is stored once and placed many times.
[`mahi/stampfit.py`](mahi/stampfit.py) finds two kinds:

* **Glyphs**, such as letters and icons. Antialiased letters often touch through faint
  pixels, so a glyph is found by its *core*, the pixels with strong contrast. Three
  contrast limits are tried. Glyphs with the same core share one stamp, in which each
  pixel is decided by majority. This is also why pairs like "rt" and "st" appear above:
  their dark pixels touch.
* **Tiles**, equal blocks on a grid of 8, 16 or 32 pixels, as in pixel art.

A stamp is kept if the detail it saves is worth more than storing it and placing it
(roughly 14 and 12 bits). Finders are applied one after another for as long as a quick
encoding gets smaller, and shapes are then fitted to what is left.

The stamp pictures are stacked in a *sheet*, which is coded like any other channel, so
they are compressed as well. Placements are sorted in reading order and stored relative
to the one before: which stamp, how much lower its bottom edge is, and the gap to its
left. Within a line of text these numbers repeat, so they take few bits.

## 5. The smooth layer

![A soft edge enlarged, the painted version of it, and the wrong pixels of the whole image](docs/images/smooth.png)

Most real logos and interfaces have soft edges. An edge pixel that a shape covers by 30%
gets 30% of its colour, which creates many colours and defeats the hard layer.

This layer has rounded rectangles, ovals and polygon outlines in units of 1/16 pixel.
Each pixel row is painted as 16 thin lines. Every line adds the exact length by which the
shape overlaps each pixel, so coverage runs from 0 to 256:

    painted = below + (colour - below) * coverage / 256

If the image has transparency, colours are first multiplied by it, as renderers do.

The search ([`mahi/smoothfit.py`](mahi/smoothfit.py)) runs that formula backwards:

1. Flat areas of one colour are the insides of shapes. The pixels between them are edges.
2. Going from the largest area to the smallest, read each edge pixel's coverage off its
   blend of the two colours beside it.
3. The line where coverage is one half is the outline, to a fraction of a pixel.
4. Fit a rounded rectangle, an oval and polygons at five accuracies to that line.
5. Score each by the error it leaves, `1.6 * log2(1 + error)` bits per sample, plus its
   own size. Pixels that a later shape will cover do not count, so a shape may simply run
   on underneath.

The search stops at once if the image has mostly hard edges. It is only used for 8-bit
images. It suits edges that were antialiased by area, as browsers and vector programs do;
sharpening filters change the blend and it gains little there.

## 6. Prediction and contexts

What remains after the layers is coded value by value, left to right and top to bottom.

![A photo, its prediction errors, and the contexts chosen for them](docs/images/contexts.png)

**Prediction.** Each value is guessed from neighbours that are already known, and only the
error is stored. The encoder uses seven of JPEG XL's predictors:

| Predictor | Guess |
|---|---|
| Zero | 0, which stores the value itself |
| Left, Top | the neighbour on that side |
| Gradient | left + top - corner, limited to the range of left and top |
| Select | left or top, whichever the gradient points to |
| Average4 | a weighted mean of six neighbours |
| Weighted | four sub-predictors, mixed by how well each did nearby |

**Contexts.** An error in a smooth sky is nearly always 0 or 1, while one in hair can be
anything. A code tuned to each case is much shorter than one code for both. A
*context* says which code to use.

Both are chosen by a decision tree, the **MA tree** (meta-adaptive), stored in the file.
Each inner node asks one question about the neighbourhood, such as "is left - corner
greater than 5?". Each leaf names a predictor and is a context. The questions can be about
position, neighbouring values and their differences, the recent error of the weighted
predictor, and the same pixel in earlier channels.

**Learning the tree** ([`mahi/modular/encode.py`](mahi/modular/encode.py)):

1. Take a sample of up to about 60,000 unpredictable pixels. Pixels that every predictor
   gets right teach little, so they are thinned out and counted with a higher weight.
2. At each node try every question with up to 48 thresholds, letting each side choose its
   own predictor. Take the split that saves the most bits.
3. Continue, up to 24 levels, while a split saves at least 24 bits, about what it costs
   to store.
4. A tree can also fit noise. So cut it back at four strengths (a split must save 24, 45,
   80 or 130 bits), really code the image with each, and keep the smallest.

The result can have hundreds of leaves, 346 for the photo above.

## 7. Copies

![A screen and the pixels in it that are not copied](docs/images/copies.png)

Screens repeat themselves. **LZ77** replaces a repeated run by "copy *length* values from
*distance* back". This is part of JPEG XL, and nearby distances in two dimensions, such as
"the row above", have short codes.

Copies and prediction get in each other's way. The errors of a good adaptive predictor
differ even where the pixels repeat, so there is nothing to copy. For palette images the
encoder therefore also tries a second kind of tree that only uses the Zero predictor:

1. Code the image without prediction and find the copies.
2. Learn a new tree from only the pixels that no copy covers.
3. Choose the copies again with the new prices, and repeat once if that helped.

**Choosing copies** ([`mahi/lz77.py`](mahi/lz77.py)). Every value has a known price in
bits, and so does every copy. Candidates are the longest repeats at the short distances,
plus those found by hashing stretches of 4 to 64 values. The encoder then walks through
the image and keeps, for each position, the cheapest way to get there. A repeat is best
entered at its start, so what it offers is a single number that holds until it ends. A
heap of these numbers finds the best offer without trying all lengths.

## 8. Entropy coding

Every symbol now has a context. [`mahi/entropy_encode.py`](mahi/entropy_encode.py) turns
the symbols into bits:

1. **Cluster.** Each code has to be described in the file, so contexts with similar
   statistics share one. The 346 contexts of the photo end up with 44 codes.
2. **Split large numbers.** A number becomes a *token*, which is entropy coded, and some
   raw low bits. Each code gets the best of 11 ways to split.
3. **Code the tokens** with ANS or with prefix codes, whichever is smaller in total. ANS
   can spend fractions of a bit, which matters when one value is very common. Prefix codes
   have cheaper descriptions, which suits small files.

The size is computed exactly before anything is written, so the encoder can compare many
alternatives cheaply.

## 9. How the encoder decides

The best route differs per image and is hard to predict, so the encoder tries several
([`mahi/encoder.py`](mahi/encoder.py)):

1. **List the candidates.** Palette, RCT, palette with stamps and with the shapes of each
   round, and all of it again on top of the smooth layer if one was found. Shapes on top
   of a smooth layer are only searched for if the smooth layer helped. With at most 64
   colours RCT is skipped.
2. **Rank them** by coding each with a small, quickly learned tree. RCT estimates are
   multiplied by 0.8, because the full tree helps those images more.
3. **Finish the best three**, plus the plain palette, with the full tree and copies. The
   plain palette is always included because the quick pass does not know about copies,
   which often save it.
4. **Refine** those within 5% of the best with the copy loop of section 7, and write the
   smallest.

The route really does vary. These are measured sizes in bytes, without the file's headers:

| Image | Palette | RCT | Palette + hard layer | Smooth layer + RCT |
|---|--:|--:|--:|--:|
| flat shapes | 1,384 | – | **1,173** | – |
| page of text | 8,348 | 11,004 | **2,152** | – |
| UI screen | **3,459** | – | 3,641 | – |
| antialiased shapes | 7,469 | 7,287 | 7,358 | **6,411** |

A dash means it was not tried or did not reach the final. The UI screen shows why the
plain palette is always finished: the quick pass put it at 6,067 bytes, far behind the
hard layer's 3,834, but copies made it the winner.

This is also where the time goes. The trade is a slow encoder for a smaller file.

## 10. The file

```
FF 4D             signature (JPEG XL has FF 0A)
image header      size, bit depth, grey or colour, alpha
frame header      one Modular frame, no filters
TOC               size of each section
global section    MA tree and its code
                  codes for the pixel data
                  list of transforms: smooth layer, palette or RCT, hard layer
                  channels that fit in 1024x1024: palette, stamp sheet, pixels
group sections    larger channels in 1024x1024 blocks (only for larger images)
```

For the flat shapes above, 1,186 bytes are spent like this:

| Part | Bytes |
|---|--:|
| headers and rounding | 14 |
| MA tree | 16 |
| transforms, nearly all of it the 16 shapes | 117 |
| pixel codes, palette and residual | 1,039 |

**What differs from JPEG XL.** Only the signature and one transform. JPEG XL numbers its
transforms 0 to 2 (RCT, palette, squeeze) and leaves 3 invalid. `.mahi` uses 3 for a
painted layer. Because the signature differs, a JPEG XL decoder refuses the file instead
of showing a wrong picture. A `.mahi` file without layers is byte for byte a JPEG XL file
apart from the signature.

**Hard layer fields**

| Field | Bits |
|---|---|
| value_bits, coord_bits, has_stamps | 5 + 4 + 1 |
| background, number of shapes | value_bits, 6 to 18 |
| each shape: kind, value, geometry | 2, value_bits, fixed-width numbers |
| stamps: sizes and placements | entropy coded, six contexts |

Positions are nearly random, so entropy coding them would save less than its code costs.
Sizes do repeat, as in rows of buttons, so one bit can say "same size as the last shape of
this kind". The README lists every geometry field.

**Smooth layer fields.** It starts with 31 where the hard layer has value_bits. Then come
the bit depth, the number of channels, whether there is alpha, the background colour and
the number of shapes. The shapes are entropy coded with ten contexts: kind, colour (new or
an earlier one), position relative to the previous shape, and size, radius, slant or
outline steps.

**Files coded by context mixing** start with `FF 4E` and share nothing with JPEG XL. The
next section explains them, and the README lists their fields.

## 11. Context mixing

The steps so far describe the image first (tree, codes, layers) and then code the pixels
with that description. Context mixing sends no description. Both sides start knowing
nothing and learn from the pixels already coded. The price is time: the decoder must
repeat every prediction, so it is as slow as the encoder.

Every value is turned into yes/no questions. For each one:

1. Several **contexts** are looked up, such as "the left pixel is this colour" or "these two
   neighbours are equal". Each remembers how often the answer was yes.
2. A small **mixer** turns these into one probability. Its weights depend on the kind of
   question, and grow for contexts that have been right.
3. An arithmetic coder stores the answer. A well predicted one costs a few hundredths of a bit.
4. The statistics and weights are adjusted towards the answer.

**Graphics** (`graphics.py`) are coded as whole colours. Where content repeats or is flat,
one question covers a whole stretch of the row. Otherwise it asks whether the pixel is one
of a few likely colours, and codes the channels of a new colour only if it is not.

For those channels, about 20 simple formulas such as left + above - above left predict the
value. Each has histograms of how far off it was so far, one per amount of local contrast,
and they give further probabilities for each bit. This matters most for smooth icons. The
idea is from [paq8px](https://github.com/hxim/paq8px). The mixer weights depend on the bit,
and on how the neighbours compare with each other. Files of the version without histograms
have another method number, and `graphics2.py` reads them.

**Photos** (`photo.py`) are coded channel by channel. Several predictions, three of them
by least squares fitted to the nearest pixels, each give a distribution of the next
value. They are mixed bit by bit as above. Pixels with equal x + 2y do not depend on each
other, so NumPy handles them together. Red also looks at green, and blue at both, but only
three such diagonals ahead. So each channel follows the one before at a distance of four
diagonals, and one step codes a diagonal of every channel. That is about twice as fast as
one channel after the other, as earlier files do (method number 1), and changes nothing
about the predictions or the size. It needs about 1 GB of memory for a million pixels.

**Choosing.** Images with few colours are coded as graphics first. If that is at least 30%
smaller than a quick look at the older methods, it is kept. Otherwise the photo coder is
tried as well, and the full search of the older methods only if neither is 5% smaller than
the quick look. `--effort 3` always tries everything.

## 12. Decoding

```mermaid
flowchart LR
    A[Read headers,<br>tree and codes] --> B[Decode each value:<br>context, symbol, prediction]
    B --> C[Paint and add<br>the hard layer]
    C --> D[Undo palette<br>or RCT]
    D --> E[Paint and add<br>the smooth layer]
    E --> F[Pixels]
```

Decoding makes no choices. It reads the transforms, decodes the values and undoes the
transforms in reverse order. The decoder needs only Python's standard library (and NumPy for files
from `photo.py`), and it also reads ordinary lossless `.jxl` files.

Files may be damaged or hostile, so the decoder checks limits such as stamp size, outline
length and coordinates, and stops with an error.

## 13. JPEG input and libjxl

**libjxl fallback.** If `imagecodecs` is installed, libjxl also encodes the image. If its
result is smaller, it is decoded, compared with the original and used, with the `.mahi`
signature.

**JPEG files.** A JPEG's pixels are expensive to store without loss, because JPEG saved
its space by discarding detail. So libjxl repacks the JPEG's own data, and the original
file can be restored byte for byte. Such a file starts with `FF 4A` and holds a JPEG XL
container. If storing the decoded pixels looks worthwhile, that is tried as well and the
smaller result is kept. Reading a repacked JPEG needs `imagecodecs`.

## 14. Where it is weak

* **Speed.** The encoder tries many candidates in Python and takes seconds to minutes. The
  other codecs are far faster.
* **Photos** gain nothing from layers. They rely on context mixing, which is slow to
  decode.
* **Hundreds of colours in a small image** make the palette a large part of a layered file.
  Context mixing has no palette and is usually chosen there.
* **Crowded or overlapping soft shapes** are sometimes missed by the smooth fitter, as the
  red areas in its picture show.
* **Letters** share a stamp only with the same font, size and position within the pixel
  grid.
* **The layered format has no version number.** A later change to the layers would need a new mark
  to keep old files readable.

## 15. Code map

| File | Role |
|---|---|
| [`mahi/encoder.py`](mahi/encoder.py) | candidates, choice, writing the file |
| [`mahi/decoder.py`](mahi/decoder.py) | reading the file |
| [`mahi/shapes.py`](mahi/shapes.py) | hard layer: painting and storage |
| [`mahi/shapefit.py`](mahi/shapefit.py), [`mahi/stampfit.py`](mahi/stampfit.py) | finding shapes and stamps |
| [`mahi/smooth.py`](mahi/smooth.py), [`mahi/smoothfit.py`](mahi/smoothfit.py) | smooth layer, and finding it |
| [`mahi/modular/forward.py`](mahi/modular/forward.py), [`transforms.py`](mahi/modular/transforms.py) | palette and RCT, and undoing every transform |
| [`mahi/modular/encode.py`](mahi/modular/encode.py), [`tree.py`](mahi/modular/tree.py), [`predict.py`](mahi/modular/predict.py) | MA tree learning, storage and predictors |
| [`mahi/mixing.py`](mahi/mixing.py) | context mixing: file format, when to try it |
| [`mahi/graphics.py`](mahi/graphics.py), [`mahi/photo.py`](mahi/photo.py) | context mixing for graphics and for photos |
| [`mahi/graphics2.py`](mahi/graphics2.py) | reading files of the earlier graphics coder |
| [`mahi/lz77.py`](mahi/lz77.py) | choosing copies |
| [`mahi/entropy_encode.py`](mahi/entropy_encode.py), [`ans_encode.py`](mahi/ans_encode.py), [`entropy.py`](mahi/entropy.py) | entropy coding and decoding |
| [`mahi/libjxl.py`](mahi/libjxl.py) | libjxl fallback and repacked JPEGs |

The pictures come from the real encoder: `python docs/figures.py` draws them again. The
photo is NASA's portrait of Eileen Collins, public domain, from scikit-image.
