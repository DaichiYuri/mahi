# Sample images and test results

## Results on 112 test images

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
