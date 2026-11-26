<!--
Copyright (c) 2026 Navid Abdollahzadeh
SPDX-License-Identifier: MIT
This file is an addition to a derived work of OpenWeedLocator
(https://github.com/geezacoleman/OpenWeedLocator), which is
Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
The original LICENSE file in this repository is unchanged.
-->

# Colour-pipeline evaluation harness

This package evaluates the **default OpenWeedLocator colour algorithms** on a public dataset. It is the first original-work slice of this official fork. It is **not** a new detector, **not** a field trial, and **not** a single accuracy score.

The harness calls `GreenOnBrown.inference()` at each image's **native resolution**. It does **not** run the `owl.py` loop or `FrameReader`. Those add actuation and display, and `FrameReader` resizes files to the configured camera resolution (default 1456×1088), which would distort 600×600 WeedsGalore tiles and change the meaning of the area threshold.

GPIO is not used on this path. Off a Raspberry Pi, OWL already mocks GPIO if you later run `owl.py` itself.

## Protocols (both are always reported)

| Protocol | Ground truth | What it fairly measures |
| --- | --- | --- |
| **A. Vegetation vs background (primary)** | Any plant class (maize + all weeds) vs soil/background | How well default OWL colour thresholds find green plants. This is the fair test. |
| **B. Weeds-only (diagnostic)** | Weed classes only; maize counts as a non-target | The known green-on-green failure mode. Report it. Do not headline it as "weed detection accuracy." |

Metrics, for each of the four colour algorithms (`exg`, `nexg`, `hsv`, `exhsv`):

- Box precision, recall, and F1 at **IoU 0.3 and IoU 0.5**
- Pixel precision, recall, F1, and IoU against the official semantic mask

`MAX_DETECTIONS = 50` (the upstream default in `utils/greenonbrown.py`) is left unchanged and is stated in the results. WeedsGalore tiles often have more than 50 instances, so the cap can hide recall.

Default / medium-preset thresholds come from `config/GENERAL_CONFIG.ini` (`[GreenOnBrown]`, `Sensitivity.active = medium`). They are **not** tuned on the test split.

`nexg` (standardised ExG) is one of the four algorithms in Coleman et al. (2022). On OpenWeedLocator **v3.27.0**, `GreenOnBrown.algorithms` registers `exg`, `exhsv`, `hsv`, and `lut` only. This harness maps `nexg` to `utils.algorithms.exg_standardised` on the detector **instance** at eval time. `utils/greenonbrown.py` is not modified.

## Dataset

**WeedsGalore**, annotated package only (`weedsgalore-dataset`, about 0.4 GB), **not** the 12 GB orthomosaics.

- Official data: <https://doidata.gfz.de/weedsgalore_e_celikkan_2024/>
- Code and description: <https://github.com/GFZ/weedsgalore>
- License: **Creative Commons Attribution 4.0 (CC BY 4.0)**. The images are **not** MIT-licensed and **must not** be committed to git.
- 156 tiles of 600×600, official spatial splits (104 / 26 / 26), semantic and instance masks, six classes (background, maize, amaranth, barnyard grass, quickweed, weed_other).
- Paper: Celikkan et al. (2025), WACV. <https://doi.org/10.1109/wacv61041.2025.00467>

Headline numbers use the official **test** split only. Validation may be used later for a clearly labelled threshold-sensitivity appendix, never mixed into the test score.

WeedsGalore is a **UAV, in-crop maize** dataset from one field near Potsdam, Germany (about 2.5 mm/pixel, 5 m flight height, RGB + red-edge + NIR). OWL's colour algorithms were validated on **ground-vehicle fallow** imagery in Australia. This eval uses **RGB only** (no red-edge or NIR). The official RGB bands are 16-bit PNGs; the harness linearly maps them to 8-bit for OWL (`value × 255 / 65535`). There is no histogram stretch.

Do **not** treat CottonWeedDet12 (CC BY-NC-4.0), CropAndWeed, or CWFID as the default set of this MIT-derived repo.

Do **not** reuse the 2022 OWL field means (about 79% precision, 52% recall) as results of this fork. Those are the original authors' field results on a different camera, height, speed, continent, and fallow setting. Cite the papers; do not copy the numbers into this fork's result tables as if they were measured here.

## Download (images stay out of git)

From the repository root, after `pip install -r non_rpi_requirements.txt`:

```bat
python eval/download_weedsgalore.py --output-dir data
```

```bash
python eval/download_weedsgalore.py --output-dir data
```

That fetches only `weedsgalore-dataset.zip` from the official GFZ index and extracts it to `data/weedsgalore-dataset`. The 12 GB orthomosaics are not downloaded. `data/` is gitignored.

If the automatic URL is blocked, download `weedsgalore-dataset.zip` yourself from the official page and pass `--zip-path path/to/weedsgalore-dataset.zip`.

The publisher did not list a checksum on the official pages (checked 27 November 2026, Asia/Tehran). The script prints a **locally computed** SHA-256 after download. It also compares that digest to one recorded from an official download on that date. That recorded digest is **not** a publisher checksum.

Expected layout under `--data-root` (default `data/weedsgalore-dataset`):

```
LICENSE.txt
splits/train.txt
splits/val.txt
splits/test.txt
<YYYY-MM-DD>/images/<id>_R.png   (also _G, _B; _NIR and _RE are ignored)
<YYYY-MM-DD>/semantics/<id>.png
<YYYY-MM-DD>/instances/<id>.png
```

## Run

From the repository root:

```bat
python eval/run_color_eval.py --dataset weedsgalore --split test --data-root data/weedsgalore-dataset
```

Writes `eval/results/color_eval.json` and `eval/results/color_eval.md`. Those result files are gitignored by default so local reports and any qualitative images are not committed by accident.

Always read **both** protocol tables. There is no headline accuracy.

The pixel mask is the filled accepted contours after `min_detection_area_percent` and `MAX_DETECTIONS`, which is what default OWL treats as detections. Bounding-box pixels that fall on soil inside a box are not counted as pixel positives.

### Smoke-testing `owl.py` on a PC (optional, not this eval)

This harness does not start `owl.py`. If you want to see the upstream colour pipeline on a still image, always pass `--input`. Without `--input`, OWL will try to open a camera:

```bat
pip install -r non_rpi_requirements.txt
python owl.py --input path\to\photo.jpg --show-display
```

`--focus` is a Pi camera tool, not the offline tester.

## Tests

The root `pytest.ini` is unchanged (this slice does not edit upstream CI config). Run:

```bat
pip install -r non_rpi_requirements.txt pytest
python -m pytest eval/tests
```

## What this slice does not do

- No model training, no agent work, no Ultralytics, no `gog` / `gog-hybrid`
- No edits to `LICENSE`, `utils/greenonbrown.py`, or other unmodified upstream source
- No WeedsGalore images in git
