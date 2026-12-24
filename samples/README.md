# Sample images and test results

## Results on 112 test images

Measured at commit `5393212`, **before** context mixing (files starting with `FF 4E`) was added. Results for
the current encoder will follow once that format is final. Settings were chosen on 56 other images. Every
`.mahi` file was decoded and matched its source exactly. Sizes are in bytes.

| Type | Images | PNG | WebP | JPEG XL e10 | `.mahi` 6ad6810 | `.mahi` 5393212 | Change |
|---|--:|--:|--:|--:|--:|--:|--:|
| App screenshots | 14 | 245,206 | 90,348 | 106,270 | 94,303 | 86,213 | -8.6% |
| Charts | 14 | 160,342 | 80,644 | 71,737 | 76,873 | 68,152 | -11.3% |
| Cutouts | 8 | 572,716 | 361,188 | 309,418 | 302,784 | 299,714 | -1.0% |
| Game screenshots | 16 | 1,133,869 | 797,550 | 766,141 | 735,346 | 721,588 | -1.9% |
| Large icons | 10 | 399,534 | 211,738 | 183,115 | 175,038 | 155,437 | -11.2% |
| Small icons | 16 | 65,727 | 46,032 | 42,803 | 40,186 | 38,035 | -5.4% |
| Photos | 12 | 1,289,856 | 957,470 | 901,843 | 888,167 | 883,645 | -0.5% |
| Textures | 10 | 620,148 | 339,078 | 351,861 | 333,106 | 327,362 | -1.7% |
| Web pages | 12 | 663,705 | 426,640 | 397,040 | 384,592 | 375,635 | -2.3% |
| **All** | 112 | 5,151,103 | 3,310,688 | 3,130,228 | 3,030,395 | 2,955,781 | -2.5% |

[`results/test_5393212.csv`](results/test_5393212.csv) has every image, with JPEG at quality 95 (which is lossy)
and encoding times. The times are with several images encoding at once.

## Sample images

16 of the 112 test images: the first two of each type whose licence allows sharing. There are no cutouts,
because their licence does not allow commercial use. Large sources were cropped, not scaled.
`.mahi` is commit `5393212`.

| Image | Size | PNG | WebP | JPEG XL e10 | `.mahi` |
|---|---|--:|--:|--:|--:|
| [`app_00.png`](images/app_00.png) | 400x300 | 16,808 | 4,402 | 4,931 | 4,409 |
| [`app_01.png`](images/app_01.png) | 238x112 | 9,482 | 3,084 | 3,446 | 3,026 |
| [`chart_00.png`](images/chart_00.png) | 400x300 | 3,962 | 1,188 | 1,349 | 1,254 |
| [`chart_01.png`](images/chart_01.png) | 400x300 | 7,403 | 4,630 | 5,945 | 3,628 |
| [`game_00.png`](images/game_00.png) | 400x300 | 86,465 | 67,146 | 58,810 | 58,221 |
| [`game_01.png`](images/game_01.png) | 320x210 | 11,495 | 6,426 | 8,595 | 6,157 |
| [`icon512_00.png`](images/icon512_00.png) | 512x512 | 9,187 | 4,650 | 5,485 | 3,916 |
| [`icon512_01.png`](images/icon512_01.png) | 512x512 | 31,241 | 15,638 | 14,065 | 10,885 |
| [`icon64_00.png`](images/icon64_00.png) | 64x64 | 2,694 | 2,136 | 1,703 | 1,505 |
| [`icon64_01.png`](images/icon64_01.png) | 64x64 | 1,057 | 780 | 732 | 639 |
| [`photo_01.png`](images/photo_01.png) | 256x256 | 142,322 | 95,640 | 91,658 | 88,418 |
| [`photo_10.png`](images/photo_10.png) | 256x256 | 109,601 | 76,874 | 70,433 | 69,172 |
| [`texture_00.png`](images/texture_00.png) | 256x256 | 156,603 | 59,908 | 65,006 | 60,984 |
| [`texture_01.png`](images/texture_01.png) | 128x128 | 27,452 | 12,912 | 11,928 | 11,297 |
| [`web_00.png`](images/web_00.png) | 400x300 | 13,838 | 8,476 | 8,957 | 7,091 |
| [`web_01.png`](images/web_01.png) | 400x300 | 21,382 | 5,144 | 5,643 | 4,191 |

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
