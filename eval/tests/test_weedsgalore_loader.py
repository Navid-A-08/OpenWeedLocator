# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Tests for the WeedsGalore loader using a tiny synthetic package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from datasets import weedsgalore
from datasets.weedsgalore import (
    CLASS_AMARANTH,
    CLASS_BACKGROUND,
    CLASS_MAIZE,
    CLASS_WEED_OTHER,
    DatasetLayoutError,
    boxes_from_instances,
    load_sample,
    protocol_boxes,
    read_official_split,
    semantic_positive_mask,
    u16_to_u8,
    validate_data_root,
)
import run_color_eval


def _write_u16_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(array, dtype="<u2")
    height, width = array.shape
    Image.frombytes("I;16", (width, height), array.tobytes()).save(path)


def _write_u8_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def make_mini_dataset(root: Path, *, include_license: bool = True) -> Path:
    """Two 8x8 official-layout tiles, 16-bit RGB, known masks and boxes."""
    data = root / "weedsgalore-dataset"
    (data / "splits").mkdir(parents=True)
    if include_license:
        (data / "LICENSE.txt").write_text("CC BY 4.0 (fixture)\n", encoding="utf-8")

    # Tile 1: maize box at (1,1,2,2) and a weed at (5,5,2,2)
    sid1 = "2023-05-25_0001"
    # Tile 2: weed only at (0,0,3,1)
    sid2 = "2023-06-06_0002"
    (data / "splits" / "train.txt").write_text(f"{sid1}\n", encoding="utf-8")
    (data / "splits" / "val.txt").write_text(f"{sid2}\n", encoding="utf-8")
    (data / "splits" / "test.txt").write_text(f"{sid1}\n{sid2}\n", encoding="utf-8")

    def write_tile(sample_id: str, semantic: np.ndarray, instance: np.ndarray) -> None:
        date = sample_id[:10]
        # Distinct 16-bit values so the 8-bit conversion can be checked.
        r = np.full((8, 8), 65535, dtype=np.uint16)
        g = np.full((8, 8), 32768, dtype=np.uint16)
        b = np.full((8, 8), 0, dtype=np.uint16)
        for band, arr in (("R", r), ("G", g), ("B", b)):
            _write_u16_png(data / date / "images" / f"{sample_id}_{band}.png", arr)
        # NIR/RE exist but must be ignored
        _write_u16_png(
            data / date / "images" / f"{sample_id}_NIR.png",
            np.full((8, 8), 12345, dtype=np.uint16),
        )
        _write_u8_png(data / date / "semantics" / f"{sample_id}.png", semantic)
        _write_u8_png(data / date / "instances" / f"{sample_id}.png", instance)

    sem1 = np.zeros((8, 8), dtype=np.uint8)
    inst1 = np.zeros((8, 8), dtype=np.uint8)
    sem1[1:3, 1:3] = CLASS_MAIZE
    inst1[1:3, 1:3] = 1
    sem1[5:7, 5:7] = CLASS_AMARANTH
    inst1[5:7, 5:7] = 2
    write_tile(sid1, sem1, inst1)

    sem2 = np.zeros((8, 8), dtype=np.uint8)
    inst2 = np.zeros((8, 8), dtype=np.uint8)
    sem2[0:1, 0:3] = CLASS_WEED_OTHER
    inst2[0:1, 0:3] = 1
    write_tile(sid2, sem2, inst2)
    return data


def test_u16_to_u8_linear_mapping():
    src = np.array([0, 32768, 65535], dtype=np.uint16)
    out = u16_to_u8(src)
    assert out.dtype == np.uint8
    assert out[0] == 0
    assert out[2] == 255
    # 32768 / 65535 * 255 == 127.502... -> 128 after rounding
    assert out[1] == 128


def test_u16_to_u8_leaves_uint8_unchanged():
    src = np.array([0, 10, 255], dtype=np.uint8)
    assert np.array_equal(u16_to_u8(src), src)


def test_validate_and_read_official_split(tmp_path: Path):
    data = make_mini_dataset(tmp_path)
    root = validate_data_root(data)
    assert read_official_split(root, "test") == ["2023-05-25_0001", "2023-06-06_0002"]
    # Pointing at the parent data/ directory is accepted
    assert validate_data_root(tmp_path) == root
    with pytest.raises(ValueError, match="Unknown split"):
        read_official_split(root, "holdout")


def test_missing_data_root_explains_official_pages(tmp_path: Path):
    with pytest.raises(DatasetLayoutError, match="doidata.gfz.de") as exc:
        validate_data_root(tmp_path / "missing")
    assert "github.com/GFZ/weedsgalore" in str(exc.value)
    assert "orthomosaic" not in str(exc.value).lower() or "not" in str(exc.value).lower()


def test_load_sample_rgb_only_native_resolution_and_boxes(tmp_path: Path):
    data = make_mini_dataset(tmp_path)
    sample = load_sample(data, "2023-05-25_0001")
    assert sample.image_bgr.shape == (8, 8, 3)
    assert sample.image_bgr.dtype == np.uint8
    # BGR: B=0, G~128, R=255
    assert sample.image_bgr[0, 0, 0] == 0
    assert sample.image_bgr[0, 0, 1] == 128
    assert sample.image_bgr[0, 0, 2] == 255
    assert {box.instance_id: box.class_id for box in sample.boxes} == {
        1: CLASS_MAIZE,
        2: CLASS_AMARANTH,
    }
    maize = next(box for box in sample.boxes if box.class_id == CLASS_MAIZE)
    assert maize.as_xywh() == (1, 1, 2, 2)
    assert maize.pixel_area == 4
    vegetation = protocol_boxes(sample, weedsgalore.VEGETATION_CLASS_IDS)
    weeds = protocol_boxes(sample, weedsgalore.WEED_CLASS_IDS)
    assert len(vegetation) == 2
    assert len(weeds) == 1
    assert weeds[0].class_id == CLASS_AMARANTH


def test_protocol_masks(tmp_path: Path):
    data = make_mini_dataset(tmp_path)
    sample = load_sample(data, "2023-05-25_0001")
    veg = semantic_positive_mask(sample.semantic, weedsgalore.VEGETATION_CLASS_IDS)
    weeds = semantic_positive_mask(sample.semantic, weedsgalore.WEED_CLASS_IDS)
    assert int(veg.sum()) == 8
    assert int(weeds.sum()) == 4
    # maize is positive in A and negative in B
    assert veg[1, 1] and not weeds[1, 1]
    assert veg[5, 5] and weeds[5, 5]
    assert not veg[0, 0]


def test_background_majority_instances_are_skipped():
    instance = np.zeros((4, 4), dtype=np.uint8)
    semantic = np.zeros((4, 4), dtype=np.uint8)
    instance[0:2, 0:2] = 1
    # instance 1 is entirely background
    semantic[2:4, 2:4] = CLASS_MAIZE
    instance[2:4, 2:4] = 2
    boxes = boxes_from_instances(instance, semantic, sample_id="fixture")
    assert len(boxes) == 1
    assert boxes[0].class_id == CLASS_MAIZE


def test_iter_split_loads_official_test(tmp_path: Path):
    data = make_mini_dataset(tmp_path)
    samples = weedsgalore.iter_split(data, "test")
    assert [s.sample_id for s in samples] == ["2023-05-25_0001", "2023-06-06_0002"]
    assert samples[1].boxes[0].as_xywh() == (0, 0, 3, 1)


def test_min_detection_area_matches_owl_formula():
    # 0.0075% of 600x600 = 27; 0.0075% of 1456x1088 is left unused here.
    assert run_color_eval.min_detection_area_from_percent(600, 600, 0.0075) == 27
    assert run_color_eval.min_detection_area_from_percent(1088, 1456, 0.0075) == max(
        1, int(round(0.0075 / 100.0 * 1456 * 1088))
    )
    assert run_color_eval.min_detection_area_from_percent(10, 10, 0.0, legacy_px=10) == 10
    assert run_color_eval.min_detection_area_from_percent(1, 1, 0.0075) == 1


def test_nexg_is_registered_on_the_eval_detector_only():
    from utils.algorithms import exg_standardised
    from utils.greenonbrown import GreenOnBrown

    untouched = GreenOnBrown()
    assert "nexg" not in untouched.algorithms
    detector = run_color_eval.make_detector()
    assert detector.algorithms["nexg"] is exg_standardised
    # The class-level / new instances must not gain the mapping as a side effect
    assert "nexg" not in GreenOnBrown().algorithms


def test_accepted_contours_respect_max_detections_and_area():
    # Three rectangles; the smallest is below the area threshold.
    mask = np.zeros((40, 40), dtype=np.uint8)
    import cv2

    cv2.rectangle(mask, (1, 1), (3, 3), 255, thickness=-1)  # tiny
    cv2.rectangle(mask, (5, 5), (20, 20), 255, thickness=-1)
    cv2.rectangle(mask, (22, 5), (38, 25), 255, thickness=-1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted, boxes = run_color_eval.accepted_contours_and_boxes(
        contours, min_detection_area=20, max_detections=1
    )
    assert len(accepted) == 1
    assert len(boxes) == 1
