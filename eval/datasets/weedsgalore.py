# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""WeedsGalore (GFZ) adapter: official splits, RGB only, native 600x600 tiles.

The annotated package is CC BY 4.0. Images are not part of this repository
and must not be re-licensed as MIT. See eval/CITATION.md.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image

from .base import Box, DatasetSpec, Sample

OFFICIAL_PAGES = (
    "https://doidata.gfz.de/weedsgalore_e_celikkan_2024/",
    "https://github.com/GFZ/weedsgalore",
)

# Official 6-class semantic IDs used by the WeedsGalore 6-class setup
# (Celikkan et al. 2025; official evaluate.py treats 0=background, 1=crop,
# and 2+ as weed classes). Names follow that paper / dataset description.
CLASS_BACKGROUND = 0
CLASS_MAIZE = 1
CLASS_AMARANTH = 2
CLASS_BARNYARD_GRASS = 3
CLASS_QUICKWEED = 4
CLASS_WEED_OTHER = 5

CLASS_NAMES = {
    CLASS_BACKGROUND: "background",
    CLASS_MAIZE: "maize",
    CLASS_AMARANTH: "amaranth",
    CLASS_BARNYARD_GRASS: "barnyard grass",
    CLASS_QUICKWEED: "quickweed",
    CLASS_WEED_OTHER: "weed_other",
}

VEGETATION_CLASS_IDS = frozenset(
    {CLASS_MAIZE, CLASS_AMARANTH, CLASS_BARNYARD_GRASS, CLASS_QUICKWEED, CLASS_WEED_OTHER}
)
WEED_CLASS_IDS = frozenset(
    {CLASS_AMARANTH, CLASS_BARNYARD_GRASS, CLASS_QUICKWEED, CLASS_WEED_OTHER}
)

OFFICIAL_SPLITS = ("train", "val", "test")
TILE_SIZE = (600, 600)  # width, height
RGB_BANDS = ("R", "G", "B")

# Official annotated package is 16-bit PNG bands. OWL colour algorithms
# expect 8-bit BGR. Linear (not histogram-stretched) mapping:
U16_MAX = 65535.0

DATASET_SPEC = DatasetSpec(
    name="WeedsGalore (annotated package, RGB only)",
    license_name="Creative Commons Attribution 4.0 (CC BY 4.0)",
    official_pages=OFFICIAL_PAGES,
    citation=(
        "Celikkan, E., Kunzmann, T., Yeskaliyev, Y., Itzerott, S., Klein, N. "
        "and Herold, M. (2025). WeedsGalore: A Multispectral and Multitemporal "
        "UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize "
        "Fields. In Proceedings of the Winter Conference on Applications of "
        "Computer Vision (WACV), pp. 4767-4777. "
        "https://doi.org/10.1109/wacv61041.2025.00467"
    ),
    image_size=TILE_SIZE,
    notes=(
        "UAV maize field near Potsdam, Germany (~2.5 mm/pixel, 5 m flight height). "
        "Official spatial splits are 104 / 26 / 26 (train / val / test). "
        "Red-edge and NIR bands are not used in this colour-pipeline eval. "
        "This is not boom-camera fallow imagery."
    ),
)

LAYOUT_HELP = (
    "Expected WeedsGalore annotated-package layout under --data-root:\n"
    "  <data-root>/LICENSE.txt\n"
    "  <data-root>/splits/train.txt\n"
    "  <data-root>/splits/val.txt\n"
    "  <data-root>/splits/test.txt\n"
    "  <data-root>/<YYYY-MM-DD>/images/<id>_R.png (and _G, _B; _NIR/_RE unused)\n"
    "  <data-root>/<YYYY-MM-DD>/semantics/<id>.png\n"
    "  <data-root>/<YYYY-MM-DD>/instances/<id>.png\n"
    "Download the annotated package only (~0.4 GB), not the 12 GB orthomosaics, from:\n"
    f"  {OFFICIAL_PAGES[0]}\n"
    f"  {OFFICIAL_PAGES[1]}\n"
    "Then run: python eval/download_weedsgalore.py --output-dir data"
)


class DatasetLayoutError(FileNotFoundError):
    """Raised when the WeedsGalore package is missing or has the wrong layout."""


def u16_to_u8(band: np.ndarray) -> np.ndarray:
    """Linearly map a 16-bit (or already 8-bit) band to uint8.

    No histogram stretch or white-balance correction is applied. This is a
    format conversion so OWL's 8-bit colour algorithms can run, not a
    tuned preprocessing step.
    """
    if band.dtype == np.uint8:
        return band
    if band.dtype == np.uint16:
        return np.clip(
            np.round(band.astype(np.float32) * (255.0 / U16_MAX)),
            0,
            255,
        ).astype(np.uint8)
    raise TypeError(f"Unsupported band dtype {band.dtype}; expected uint8 or uint16")


def load_rgb_bgr(data_root: Path, sample_id: str) -> tuple[np.ndarray, dict[str, Path]]:
    """Load official R/G/B bands and stack as 8-bit BGR. Ignores NIR and RE."""
    date = sample_id[:10]
    image_dir = Path(data_root) / date / "images"
    paths: dict[str, Path] = {}
    bands = {}
    for name in RGB_BANDS:
        path = image_dir / f"{sample_id}_{name}.png"
        if not path.is_file():
            raise DatasetLayoutError(
                f"Missing RGB band {path}. {LAYOUT_HELP}"
            )
        paths[name] = path
        bands[name] = u16_to_u8(np.array(Image.open(path)))
    # OWL / OpenCV use BGR
    image = np.dstack([bands["B"], bands["G"], bands["R"]])
    if image.shape[0] != TILE_SIZE[1] or image.shape[1] != TILE_SIZE[0]:
        # Do not resize. Native resolution is required for this eval.
        # A surprising size is reported, not silently resampled.
        warnings.warn(
            f"{sample_id}: RGB shape is {image.shape[:2][::-1]}, "
            f"official tiles are {TILE_SIZE[0]}x{TILE_SIZE[1]}. "
            "The harness will use the native size without resizing.",
            stacklevel=2,
        )
    return image, paths


def _load_label(path: Path, kind: str, sample_id: str) -> np.ndarray:
    if not path.is_file():
        raise DatasetLayoutError(f"Missing {kind} mask {path}. {LAYOUT_HELP}")
    arr = np.array(Image.open(path))
    if arr.ndim != 2:
        raise ValueError(f"{kind} mask {path} has shape {arr.shape}; expected HW")
    return arr


def boxes_from_instances(
    instance: np.ndarray,
    semantic: np.ndarray,
    sample_id: str = "",
) -> list[Box]:
    """One box per instance ID > 0, labelled by majority semantic class."""
    if instance.shape != semantic.shape:
        raise ValueError(
            f"{sample_id}: instance shape {instance.shape} != semantic {semantic.shape}"
        )
    ids = np.unique(instance)
    nonzero = [int(i) for i in ids if int(i) != 0]
    if len(nonzero) >= 255 and instance.dtype == np.uint8:
        warnings.warn(
            f"{sample_id}: instance mask uses {len(nonzero)} unique IDs in a "
            "uint8 image (max 255). IDs may have collided. Official test/val "
            "tiles in the published package stay below this cap; this tile's "
            "box counts may be incomplete.",
            stacklevel=2,
        )
    boxes: list[Box] = []
    for iid in nonzero:
        mask = instance == iid
        pixel_area = int(mask.sum())
        if pixel_area == 0:
            continue
        classes, counts = np.unique(semantic[mask], return_counts=True)
        class_id = int(classes[int(np.argmax(counts))])
        if class_id == CLASS_BACKGROUND:
            continue
        rows, cols = np.where(mask)
        y = int(rows.min())
        x = int(cols.min())
        h = int(rows.max()) - y + 1
        w = int(cols.max()) - x + 1
        boxes.append(
            Box(
                x=x,
                y=y,
                w=w,
                h=h,
                class_id=class_id,
                instance_id=iid,
                pixel_area=pixel_area,
            )
        )
    return boxes


def semantic_positive_mask(semantic: np.ndarray, class_ids: Iterable[int]) -> np.ndarray:
    """Boolean mask of pixels whose class is in ``class_ids``."""
    wanted = np.fromiter(class_ids, dtype=semantic.dtype)
    return np.isin(semantic, wanted)


def read_official_split(data_root: Path, split: str) -> list[str]:
    if split not in OFFICIAL_SPLITS:
        raise ValueError(
            f"Unknown split {split!r}. Official WeedsGalore splits are {OFFICIAL_SPLITS}."
        )
    split_path = Path(data_root) / "splits" / f"{split}.txt"
    if not split_path.is_file():
        raise DatasetLayoutError(f"Missing official split file {split_path}. {LAYOUT_HELP}")
    ids = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines()]
    ids = [line for line in ids if line and not line.startswith("#")]
    if not ids:
        raise DatasetLayoutError(f"Official split file {split_path} is empty. {LAYOUT_HELP}")
    return ids


def validate_data_root(data_root: Path) -> Path:
    """Check the published annotated-package layout. Does not download."""
    root = Path(data_root)
    if not root.is_dir():
        raise DatasetLayoutError(
            f"WeedsGalore data root does not exist: {root}\n{LAYOUT_HELP}"
        )
    # Allow a nested weedsgalore-dataset/ directory if the user pointed at data/
    if not (root / "splits" / "test.txt").is_file() and (
        root / "weedsgalore-dataset" / "splits" / "test.txt"
    ).is_file():
        root = root / "weedsgalore-dataset"
    required = [
        root / "splits" / "train.txt",
        root / "splits" / "val.txt",
        root / "splits" / "test.txt",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise DatasetLayoutError(
            "WeedsGalore official split files are missing:\n  "
            + "\n  ".join(missing)
            + "\n"
            + LAYOUT_HELP
        )
    license_path = root / "LICENSE.txt"
    if not license_path.is_file():
        warnings.warn(
            f"No LICENSE.txt under {root}. The official annotated package "
            "includes a CC BY 4.0 LICENSE.txt. Confirm you used the official download.",
            stacklevel=2,
        )
    return root.resolve()


def load_sample(data_root: Path, sample_id: str) -> Sample:
    root = Path(data_root)
    date = sample_id[:10]
    image, band_paths = load_rgb_bgr(root, sample_id)
    semantic = _load_label(root / date / "semantics" / f"{sample_id}.png", "semantic", sample_id)
    instance = _load_label(root / date / "instances" / f"{sample_id}.png", "instance", sample_id)
    if semantic.shape != image.shape[:2] or instance.shape != image.shape[:2]:
        raise ValueError(
            f"{sample_id}: mask size (semantic {semantic.shape}, instance "
            f"{instance.shape}) does not match RGB {image.shape[:2]}. "
            "The harness will not resize."
        )
    boxes = boxes_from_instances(instance, semantic, sample_id=sample_id)
    paths = dict(band_paths)
    paths["semantic"] = root / date / "semantics" / f"{sample_id}.png"
    paths["instance"] = root / date / "instances" / f"{sample_id}.png"
    return Sample(
        sample_id=sample_id,
        image_bgr=image,
        semantic=semantic,
        instance=instance,
        boxes=boxes,
        source_paths=paths,
    )


def iter_split(data_root: Path | str, split: str) -> list[Sample]:
    """Load every tile of an official split at native resolution, RGB only."""
    root = validate_data_root(Path(data_root))
    samples = []
    for sample_id in read_official_split(root, split):
        samples.append(load_sample(root, sample_id))
    return samples


def protocol_boxes(sample: Sample, class_ids: Iterable[int]) -> list[Box]:
    wanted = set(class_ids)
    return [box for box in sample.boxes if box.class_id in wanted]
