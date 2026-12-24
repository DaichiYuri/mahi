# Sample images and test results

## Results on 114 new test images

Measured once at commit `6d602b7`, which predicts the colour channels of graphics with error
histograms, and side by side at `5844abd`, just before it. None of these images, nor any related to
them, were used before. Every `.mahi` file was decoded and matched its source exactly. Sizes are in
bytes, times are averages per image with eight images running at once. The 14 web images are crops of
only five pages.

| Type | Images | PNG | WebP | JPEG XL e10 | `.mahi` 5844abd | `.mahi` 6d602b7 | Change | Encode, before / after | Decode, before / after |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 179,155 | 68,952 | 81,547 | 48,386 | 47,435 | -2.0% | 10 / 10 s | 3 / 3 s |
| Charts | 14 | 172,474 | 79,068 | 70,302 | 49,131 | 47,384 | -3.6% | 6 / 6 s | 3 / 4 s |
| Cutouts | 8 | 853,840 | 537,254 | 474,632 | 426,421 | 426,191 | -0.1% | 132 / 148 s | 32 / 32 s |
| Game screenshots | 16 | 1,371,738 | 973,862 | 888,509 | 773,867 | 772,344 | -0.2% | 75 / 87 s | 26 / 31 s |
| Large icons | 10 | 416,034 | 221,958 | 188,224 | 133,640 | 116,101 | -13.1% | 56 / 53 s | 17 / 26 s |
| Small icons | 16 | 53,084 | 36,572 | 33,034 | 26,663 | 24,327 | -8.8% | 8 / 5 s | 3 / 2 s |
| Photos | 12 | 1,164,118 | 925,874 | 868,812 | 803,903 | 803,903 | 0.0% | 50 / 43 s | 23 / 22 s |
| Textures | 10 | 728,220 | 398,762 | 387,648 | 336,478 | 335,992 | -0.1% | 34 / 40 s | 17 / 18 s |
| Web pages | 14 | 489,364 | 255,310 | 241,708 | 188,827 | 184,869 | -2.1% | 48 / 49 s | 11 / 15 s |
| **All** | 114 | 5,428,027 | 3,497,612 | 3,234,416 | 2,787,316 | 2,758,546 | -1.0% | 42 / 44 s | 14 / 16 s |

* `.mahi` is smaller than WebP and than JPEG XL (efforts 7, 9 and 10) on all 114 images.
* Graphics and icons (68 images) are 5.9% smaller than before. Photos do not use the new code.
* Two very small files grew by one byte each: `chart_02` (120 to 121) and `web_04` (21 to 22).
* The slowest image took 409 s to encode, the slowest to decode 75 s.

[`results/test2_6d602b7.csv`](results/test2_6d602b7.csv) and
[`results/test2_5844abd.csv`](results/test2_5844abd.csv) have every image.

### Compared with paq8px, and times of all codecs

The same 114 images and the same `.mahi` files.

| Type | Images | PNG | WebP lossless | JPEG XL e10 | `.mahi` | paq8px | paq8px smaller than `.mahi` by |
|---|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 179,155 | 68,952 | 81,547 | **47,435** | 43,553 | 8.2% |
| Charts | 14 | 172,474 | 79,068 | 70,302 | **47,384** | 42,988 | 9.3% |
| Cutouts | 8 | 853,840 | 537,254 | 474,632 | **426,191** | 386,306 | 9.4% |
| Game screenshots | 16 | 1,371,738 | 973,862 | 888,509 | **772,344** | 696,135 | 9.9% |
| Large icons | 10 | 416,034 | 221,958 | 188,224 | **116,101** | 82,787 | 28.7% |
| Small icons | 16 | 53,084 | 36,572 | 33,034 | **24,327** | 20,909 | 14.1% |
| Photos | 12 | 1,164,118 | 925,874 | 868,812 | **803,903** | 761,356 | 5.3% |
| Textures | 10 | 728,220 | 398,762 | 387,648 | **335,992** | 312,966 | 6.9% |
| Web pages | 14 | 489,364 | 255,310 | 241,708 | **184,869** | 161,254 | 12.8% |
| **All** | 114 | 5,428,027 | 3,497,612 | 3,234,416 | **2,758,546** | 2,508,254 | 9.1% |

`.mahi` is smaller than PNG, WebP and JPEG XL on every one of these images: in total 21.1% smaller
than WebP and 14.7% smaller than JPEG XL. paq8px, a much stronger general compressor, is another
9.1% smaller; `.mahi` is as small or smaller on 7 of the images.

Average time per image to encode / decode, with three images running at once on the same computer.
`.mahi` is pure Python with NumPy; the others are compiled C or C++. paq8px is v218 at level 5,
decoded and timed on two images of each type. Images of up to 256 colours were also tried with a
palette in paq8px, and its smaller result counts; the time is for that result alone.
The times in the table further up were measured with eight images at once, so they are longer.

| Type | PNG | WebP lossless | JPEG XL e10 | `.mahi` | paq8px |
|---|--:|--:|--:|--:|--:|
| App screenshots | 0.01 s / 1.1 ms | 0.57 s / 0.7 ms | 0.33 s / 6.7 ms | 7.7 s / 2.8 s | 23 s / 20 s |
| Charts | 9.5 ms / 0.9 ms | 0.63 s / 0.8 ms | 0.29 s / 6.1 ms | 4.8 s / 2.9 s | 22 s / 14 s |
| Cutouts | 0.11 s / 2.4 ms | 3.4 s / 2.0 ms | 1.7 s / 0.02 s | 70 s / 18 s | 44 s / 39 s |
| Game screenshots | 0.08 s / 2.3 ms | 2.8 s / 1.9 ms | 1.6 s / 0.02 s | 43 s / 16 s | 40 s / 46 s |
| Large icons | 0.08 s / 3.4 ms | 1.5 s / 2.1 ms | 2.4 s / 0.04 s | 33 s / 17 s | 104 s / 99 s |
| Small icons | 2.9 ms / 0.2 ms | 0.11 s / 0.4 ms | 0.07 s / 1.1 ms | 4.7 s / 2.0 s | 2.3 s / 2.4 s |
| Photos | 0.04 s / 1.8 ms | 2.0 s / 1.8 ms | 1.2 s / 0.02 s | 24 s / 12 s | 28 s / 28 s |
| Textures | 0.04 s / 1.3 ms | 2.0 s / 1.1 ms | 1.1 s / 9.7 ms | 23 s / 11 s | 22 s / 27 s |
| Web pages | 0.02 s / 1.5 ms | 1.2 s / 1.1 ms | 0.67 s / 0.01 s | 26 s / 9.2 s | 28 s / 22 s |
| **All** | 0.04 s / 1.6 ms | 1.5 s / 1.2 ms | 0.94 s / 0.01 s | 24 s / 9.2 s | 32 s / 33 s |

[`results/test2_paq8px.csv`](results/test2_paq8px.csv) and [`results/test2_times.csv`](results/test2_times.csv)
have every image.

### Faster decoding

The same images at commit `b362b53`, which codes the channels of photos side by side, against
`6d602b7` in the tables above. Average times per image, with three images running at once. Every
file was decoded and matched its source exactly.

| Type | Images | Bytes before | Bytes after | Encode before | Encode after | Decode before | Decode after | Decode change |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 47,435 | 47,435 | 7.7 s | 7.7 s | 2.8 s | 2.5 s | -11% |
| Charts | 14 | 47,384 | 47,384 | 4.8 s | 4.5 s | 2.9 s | 2.5 s | -14% |
| Cutouts | 8 | 426,191 | 426,192 | 70 s | 60 s | 18 s | 9.7 s | -45% |
| Game screenshots | 16 | 772,344 | 772,346 | 43 s | 36 s | 16 s | 11 s | -31% |
| Large icons | 10 | 116,101 | 116,101 | 33 s | 30 s | 17 s | 15 s | -12% |
| Small icons | 16 | 24,327 | 24,326 | 4.7 s | 3.3 s | 2.0 s | 1.7 s | -16% |
| Photos | 12 | 803,903 | 803,902 | 24 s | 18 s | 12 s | 6.4 s | -44% |
| Textures | 10 | 335,992 | 335,993 | 23 s | 18 s | 11 s | 6.9 s | -38% |
| Web pages | 14 | 184,869 | 184,869 | 26 s | 24 s | 9.2 s | 7.2 s | -22% |
| **All** | 114 | 2,758,546 | 2,758,548 | 24 s | 20 s | 9.2 s | 6.5 s | -29% |

The slowest image to decode takes 36 s instead of 42 s. [`results/test2_times_b362b53.csv`](results/test2_times_b362b53.csv)
has every image.

## Earlier results on 112 other test images

Measured once at commit `cb3e105`, after all settings were final. Settings were chosen on 56 other
images. Every `.mahi` file was decoded and matched its source exactly. Sizes are in bytes, times are
averages per image with five images running at once.

| Type | Images | PNG | WebP | JPEG XL e10 | `.mahi` 6ad6810 | `.mahi` 5393212 | `.mahi` cb3e105 | Change from 6ad6810 | Encode | Decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 245,206 | 90,348 | 106,270 | 94,303 | 86,213 | 67,267 | -28.7% | 10 s | 3 s |
| Charts | 14 | 160,342 | 80,644 | 71,737 | 76,873 | 68,152 | 46,490 | -39.5% | 9 s | 3 s |
| Cutouts | 8 | 572,716 | 361,188 | 309,418 | 302,784 | 299,714 | 280,891 | -7.2% | 49 s | 18 s |
| Game screenshots | 16 | 1,133,869 | 797,550 | 766,141 | 735,346 | 721,588 | 643,188 | -12.5% | 42 s | 15 s |
| Large icons | 10 | 399,534 | 211,738 | 183,115 | 175,038 | 155,437 | 125,099 | -28.5% | 43 s | 15 s |
| Small icons | 16 | 65,727 | 46,032 | 42,803 | 40,186 | 38,035 | 34,569 | -14.0% | 7 s | 2 s |
| Photos | 12 | 1,289,856 | 957,470 | 901,843 | 888,167 | 883,645 | 820,844 | -7.6% | 29 s | 14 s |
| Textures | 10 | 620,148 | 339,078 | 351,861 | 333,106 | 327,362 | 302,690 | -9.1% | 19 s | 8 s |
| Web pages | 12 | 663,705 | 426,640 | 397,040 | 384,592 | 375,635 | 333,283 | -13.3% | 34 s | 12 s |
| **All** | 112 | 5,151,103 | 3,310,688 | 3,130,228 | 3,030,395 | 2,955,781 | 2,654,321 | -12.4% | 25 s | 9 s |

* `6ad6810` is before this round of work, `5393212` before context mixing (files starting with `FF 4E`).
* `.mahi` is smaller than WebP and than JPEG XL (efforts 7, 9 and 10) on all 112 images.
* No image is larger than at `6ad6810`. Two are slightly larger than at `5393212`: `cutout_06` (0.1%) and
  `icon64_03` (3.9%).
* The slowest image to encode took 128 s, the slowest to decode 50 s. WebP and JPEG XL are far faster.

[`results/test_cb3e105.csv`](results/test_cb3e105.csv) has every image, with JPEG at quality 95 (which is lossy)
and both times. [`results/test_5393212.csv`](results/test_5393212.csv) has the results of the earlier commits.

## Sample images

16 of the 112 test images: the first two of each type whose licence allows sharing. There are no cutouts,
because their licence does not allow commercial use. Large sources were cropped, not scaled.
`.mahi` is commit `cb3e105`.

| Image | Size | PNG | WebP | JPEG XL e10 | `.mahi` |
|---|---|--:|--:|--:|--:|
| [`app_00.png`](images/app_00.png) | 400x300 | 16,808 | 4,402 | 4,931 | 3,234 |
| [`app_01.png`](images/app_01.png) | 238x112 | 9,482 | 3,084 | 3,446 | 2,517 |
| [`chart_00.png`](images/chart_00.png) | 400x300 | 3,962 | 1,188 | 1,349 | 798 |
| [`chart_01.png`](images/chart_01.png) | 400x300 | 7,403 | 4,630 | 5,945 | 1,930 |
| [`game_00.png`](images/game_00.png) | 400x300 | 86,465 | 67,146 | 58,810 | 50,335 |
| [`game_01.png`](images/game_01.png) | 320x210 | 11,495 | 6,426 | 8,595 | 3,831 |
| [`icon512_00.png`](images/icon512_00.png) | 512x512 | 9,187 | 4,650 | 5,485 | 1,868 |
| [`icon512_01.png`](images/icon512_01.png) | 512x512 | 31,241 | 15,638 | 14,065 | 7,611 |
| [`icon64_00.png`](images/icon64_00.png) | 64x64 | 2,694 | 2,136 | 1,703 | 1,467 |
| [`icon64_01.png`](images/icon64_01.png) | 64x64 | 1,057 | 780 | 732 | 536 |
| [`photo_01.png`](images/photo_01.png) | 256x256 | 142,322 | 95,640 | 91,658 | 73,998 |
| [`photo_10.png`](images/photo_10.png) | 256x256 | 109,601 | 76,874 | 70,433 | 52,464 |
| [`texture_00.png`](images/texture_00.png) | 256x256 | 156,603 | 59,908 | 65,006 | 58,563 |
| [`texture_01.png`](images/texture_01.png) | 128x128 | 27,452 | 12,912 | 11,928 | 11,297 |
| [`web_00.png`](images/web_00.png) | 400x300 | 13,838 | 8,476 | 8,957 | 4,873 |
| [`web_01.png`](images/web_01.png) | 400x300 | 21,382 | 5,144 | 5,643 | 3,429 |

To measure them yourself: `python bench/corpus.py samples/images out.csv`

## Credits

These images keep their own licences, not the one of this project. Those larger than the size above were
cropped, some were converted to PNG, and nothing else was changed. Licence texts:
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/),
[Matplotlib](MATPLOTLIB-LICENSE.txt).

| Image | Original file | Author | Licence | |
|---|---|---|---|---|
| `app_00.png` | nodes_and_scenes_05_editor_with_label.webp | Juan Linietsky, Ariel Manzur and the Godot community | CC BY 3.0 | [source](https://github.com/godotengine/godot-docs) |
| `app_01.png` | scripting_first_script_print_hello_world.webp | Juan Linietsky, Ariel Manzur and the Godot community | CC BY 3.0 | [source](https://github.com/godotengine/godot-docs) |
| `chart_00.png` | single_point.png | Matplotlib Development Team | Matplotlib licence | [source](https://github.com/matplotlib/matplotlib) |
| `chart_01.png` | figure_legend.png | Matplotlib Development Team | Matplotlib licence | [source](https://github.com/matplotlib/matplotlib) |
| `game_00.png` | Broforce_boss_rocket.png | Free Lives Games | CC BY-SA 3.0 | [source](https://commons.wikimedia.org/wiki/File:Broforce_boss_rocket.png) |
| `game_01.png` | Stay_Frosty_(SpiceWare)_1.png | Darrell Spice Jr. | public domain | [source](https://commons.wikimedia.org/wiki/File:Stay_Frosty_(SpiceWare)_1.png) |
| `icon512_00.png` | actions-format-justify-center.png | Tango Icon Library | public domain | [source](https://github.com/nigeltao/tango-icon-library-pngs) |
| `icon512_01.png` | mimetypes-font-x-generic.png | Tango Icon Library | public domain | [source](https://github.com/nigeltao/tango-icon-library-pngs) |
| `icon64_00.png` | actions-go-up.png | Tango Icon Library | public domain | [source](https://github.com/nigeltao/tango-icon-library-pngs) |
| `icon64_01.png` | actions-format-justify-center.png | Tango Icon Library | public domain | [source](https://github.com/nigeltao/tango-icon-library-pngs) |
| `photo_01.png` | kodim21.png | Eastman Kodak Company | released for unrestricted usage | [source](http://r0k.us/graphics/kodak/) |
| `photo_10.png` | kodim19.png | Eastman Kodak Company | released for unrestricted usage | [source](http://r0k.us/graphics/kodak/) |
| `texture_00.png` | pkw_wall01g.png | Philip Klevestav | CC BY 3.0 | [source](http://www.philipk.net/) |
| `texture_01.png` | {pkw_wooden01.png | Philip Klevestav | CC BY 3.0 | [source](http://www.philipk.net/) |
| `web_00.png` | duckduckgo.com.png | Dominic Szablewski, phoboslab.org (QOI benchmark suite) | CC0 1.0 | [source](https://qoiformat.org/benchmark/) |
| `web_01.png` | duckduckgo.com.png | Dominic Szablewski, phoboslab.org (QOI benchmark suite) | CC0 1.0 | [source](https://qoiformat.org/benchmark/) |
