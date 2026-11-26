# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Run default OWL colour algorithms on an official WeedsGalore split.

Call GreenOnBrown.inference() at each tile's native resolution. Do not go
through owl.py or FrameReader (those add actuation, display, and a forced
resize to 1456x1088). GPIO is not used on this path.

Example (from the repository root):

    python eval/run_color_eval.py --dataset weedsgalore --split test --data-root data/weedsgalore-dataset
"""

from __future__ import annotations

import argparse
import configparser
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Repo root first so "utils" is the OWL package, not some other install.
_EVAL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EVAL_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from utils.algorithms import exg_standardised  # noqa: E402
from utils.greenonbrown import MAX_DETECTIONS, GreenOnBrown  # noqa: E402

import metrics  # noqa: E402
import report  # noqa: E402
from datasets.weedsgalore import (  # noqa: E402
    DATASET_SPEC,
    VEGETATION_CLASS_IDS,
    WEED_CLASS_IDS,
    iter_split,
    protocol_boxes,
    semantic_positive_mask,
    validate_data_root,
)

# Four algorithms from Coleman et al. 2022. Current default / medium-preset
# thresholds come from config/GENERAL_CONFIG.ini. gog / gog-hybrid are
# intentionally excluded from this slice (optional AGPL path).
DEFAULT_ALGORITHMS = ("exg", "nexg", "hsv", "exhsv")
DEFAULT_OWL_TAG = "v3.27.0"
DEFAULT_OWL_SHA = "2878f198ef182864874683b886b74c774153acda"
IOU_THRESHOLDS = (0.3, 0.5)

# v3.27.0 GreenOnBrown.algorithms maps exg, exhsv, hsv, and lut only.
# Older OWL code and the 2022 paper call standardised ExG "nexg"
# (see benchmarks/v1_vs_current.py). The harness registers that mapping
# on the detector *instance* at eval time. utils/greenonbrown.py is not
# modified.
NEXG_NOTE = (
    "nexg is not registered in GreenOnBrown.algorithms on v3.27.0. "
    "This harness maps nexg to utils.algorithms.exg_standardised on the "
    "detector instance at eval time only, which is the algorithm historically "
    "called nexg in OWL and in the 2022 paper."
)


def min_detection_area_from_percent(
    height: int,
    width: int,
    min_detection_area_percent: float,
    legacy_px: int = 10,
) -> int:
    """Match owl.py: percent of the current frame, otherwise legacy pixels.

    ``max(1, int(round(percent / 100.0 * height * width)))``
    """
    if min_detection_area_percent > 0:
        return max(
            1,
            int(round(min_detection_area_percent / 100.0 * width * height)),
        )
    return max(1, int(legacy_px))



def _config_path_for_report(config_path: Path) -> str:
    try:
        return config_path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(config_path).as_posix()


def load_gob_thresholds(config_path: Path) -> tuple[dict[str, Any], str, str]:
    """Read default Green-on-Brown thresholds from GENERAL_CONFIG.ini."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    if not parser.read(config_path, encoding="utf-8"):
        raise FileNotFoundError(f"Could not read OWL config {config_path}")
    if not parser.has_section("GreenOnBrown"):
        raise ValueError(f"{config_path} has no [GreenOnBrown] section")
    section = parser["GreenOnBrown"]
    thresholds = {
        "exg_min": section.getint("exg_min"),
        "exg_max": section.getint("exg_max"),
        "hue_min": section.getint("hue_min"),
        "hue_max": section.getint("hue_max"),
        "saturation_min": section.getint("saturation_min"),
        "saturation_max": section.getint("saturation_max"),
        "brightness_min": section.getint("brightness_min"),
        "brightness_max": section.getint("brightness_max"),
        "invert_hue": section.getboolean("invert_hue"),
        "min_detection_area_percent": section.getfloat("min_detection_area_percent"),
    }
    sensitivity = "medium"
    if parser.has_section("Sensitivity"):
        sensitivity = parser["Sensitivity"].get("active", "medium")
    return thresholds, "GreenOnBrown", sensitivity


def make_detector() -> GreenOnBrown:
    """GreenOnBrown with nexg registered on this instance only."""
    detector = GreenOnBrown()
    detector.algorithms["nexg"] = exg_standardised
    return detector


def accepted_contours_and_boxes(
    contours,
    min_detection_area: int,
    max_detections: int = MAX_DETECTIONS,
):
    """Re-apply GreenOnBrown.inference's area filter and MAX_DETECTIONS cap.

    inference() returns every contour from findContours, plus boxes for the
    accepted subset. Re-filtering here yields the accepted contours so a
    pixel mask can be drawn without changing utils/greenonbrown.py.
    """
    valid = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_detection_area:
            valid.append((area, contour))
    if len(valid) > max_detections:
        valid.sort(key=lambda item: item[0], reverse=True)
        valid = valid[:max_detections]
    boxes = [list(cv2.boundingRect(contour)) for _, contour in valid]
    return [contour for _, contour in valid], boxes


def detection_mask(image_shape: tuple[int, int], contours) -> np.ndarray:
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    if contours:
        cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
    return mask


def run_inference(
    detector: GreenOnBrown,
    image_bgr: np.ndarray,
    algorithm: str,
    thresholds: dict[str, Any],
    min_detection_area: int,
    max_detections: int = MAX_DETECTIONS,
) -> tuple[list[list[int]], np.ndarray]:
    kwargs = {
        "exg_min": thresholds["exg_min"],
        "exg_max": thresholds["exg_max"],
        "hue_min": thresholds["hue_min"],
        "hue_max": thresholds["hue_max"],
        "saturation_min": thresholds["saturation_min"],
        "saturation_max": thresholds["saturation_max"],
        "brightness_min": thresholds["brightness_min"],
        "brightness_max": thresholds["brightness_max"],
        "invert_hue": thresholds["invert_hue"],
        "min_detection_area": min_detection_area,
        "show_display": False,
        "algorithm": algorithm,
    }
    contours, boxes, _centres, _image = detector.inference(image_bgr, **kwargs)
    accepted, filtered_boxes = accepted_contours_and_boxes(
        contours, min_detection_area, max_detections=max_detections
    )
    # Prefer boxes produced by inference(); they should match the re-filter.
    # If a future OWL change returns a different box list, the re-filtered
    # list stays consistent with the pixel mask.
    if list(map(list, boxes)) != [list(b) for b in filtered_boxes]:
        boxes = filtered_boxes
    mask = detection_mask(image_bgr.shape, accepted)
    return [list(b) for b in boxes], mask


def _empty_protocol_accums() -> dict[str, metrics.CountAccumulator]:
    return {
        "box_iou_0_3": metrics.CountAccumulator(),
        "box_iou_0_5": metrics.CountAccumulator(),
        "pixel": metrics.CountAccumulator(),
    }


def evaluate(
    data_root: Path,
    split: str,
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
    config_path: Path | None = None,
    max_detections: int = MAX_DETECTIONS,
    owl_tag: str = DEFAULT_OWL_TAG,
    owl_sha: str = DEFAULT_OWL_SHA,
) -> dict[str, Any]:
    if config_path is None:
        config_path = _REPO_ROOT / "config" / "GENERAL_CONFIG.ini"
    thresholds, section, sensitivity = load_gob_thresholds(config_path)
    root = validate_data_root(data_root)
    samples = iter_split(root, split)
    if not samples:
        raise RuntimeError(f"No samples loaded from {root} split {split}")

    height, width = samples[0].image_bgr.shape[:2]
    min_area = min_detection_area_from_percent(
        height, width, thresholds["min_detection_area_percent"]
    )

    def _instance_stats(class_ids) -> tuple[int, int, int]:
        total = 0
        below = 0
        tiles_over = 0
        for sample in samples:
            boxes = protocol_boxes(sample, class_ids)
            total += len(boxes)
            below += sum(
                1
                for box in boxes
                if box.pixel_area is not None and box.pixel_area <= min_area
            )
            if len(boxes) > max_detections:
                tiles_over += 1
        return total, below, tiles_over

    a_total, a_below, a_over = _instance_stats(VEGETATION_CLASS_IDS)
    b_total, b_below, b_over = _instance_stats(WEED_CLASS_IDS)

    detector = make_detector()
    algorithm_rows: list[dict[str, Any]] = []
    for algorithm in algorithms:
        if algorithm not in detector.algorithms:
            raise ValueError(
                f"Unknown algorithm {algorithm!r}. Registered: "
                f"{sorted(detector.algorithms)}"
            )
        acc_a = _empty_protocol_accums()
        acc_b = _empty_protocol_accums()
        for sample in samples:
            # Native resolution: never resize to 1456x1088.
            min_area_sample = min_detection_area_from_percent(
                sample.image_bgr.shape[0],
                sample.image_bgr.shape[1],
                thresholds["min_detection_area_percent"],
            )
            pred_boxes, pred_mask = run_inference(
                detector,
                sample.image_bgr,
                algorithm,
                thresholds,
                min_area_sample,
                max_detections=max_detections,
            )
            pred_mask_bool = pred_mask > 0
            for proto, class_ids, acc in (
                ("a", VEGETATION_CLASS_IDS, acc_a),
                ("b", WEED_CLASS_IDS, acc_b),
            ):
                gt_boxes = metrics.boxes_as_xywh(protocol_boxes(sample, class_ids))
                for thr, key in ((0.3, "box_iou_0_3"), (0.5, "box_iou_0_5")):
                    tp, fp, fn = metrics.match_boxes(pred_boxes, gt_boxes, thr)
                    acc[key].add(tp, fp, fn)
                gt_mask = semantic_positive_mask(sample.semantic, class_ids)
                tp, fp, fn = metrics.pixel_confusion(pred_mask_bool, gt_mask)
                acc["pixel"].add(tp, fp, fn)

        def _pack(accums: dict[str, metrics.CountAccumulator]) -> dict[str, Any]:
            return {
                "box_iou_0_3": accums["box_iou_0_3"].as_dict(),
                "box_iou_0_5": accums["box_iou_0_5"].as_dict(),
                "pixel": accums["pixel"].as_dict(include_iou=True),
            }

        notes = NEXG_NOTE if algorithm == "nexg" else ""
        algorithm_rows.append(
            {
                "algorithm": algorithm,
                "max_detections": max_detections,
                "min_detection_area_pixels": min_area,
                "notes": notes,
                "protocols": {
                    "a_vegetation": _pack(acc_a),
                    "b_weeds": _pack(acc_b),
                },
            }
        )

    result = {
        "title": "Colour-pipeline evaluation on WeedsGalore",
        "headline_accuracy": None,
        "dataset": {
            "name": DATASET_SPEC.name,
            "license_name": DATASET_SPEC.license_name,
            "official_pages": list(DATASET_SPEC.official_pages),
            "citation": DATASET_SPEC.citation,
            "split": split,
            "image_count": len(samples),
            "image_width": width,
            "image_height": height,
            "rgb_only": True,
            "notes": DATASET_SPEC.notes,
            "protocol_a_instances": a_total,
            "protocol_a_instances_below_area": a_below,
            "protocol_b_instances": b_total,
            "protocol_b_instances_below_area": b_below,
            "tiles_over_max_detections_a": a_over,
            "tiles_over_max_detections_b": b_over,
        },
        "owl": {
            "tag": owl_tag,
            "sha": owl_sha,
            "inference": "GreenOnBrown.inference at native resolution",
            "frame_reader_used": False,
            "owl_py_loop_used": False,
        },
        "config": {
            "config_path": _config_path_for_report(config_path),
            "section": section,
            "sensitivity_active": sensitivity,
            "thresholds": {
                key: thresholds[key]
                for key in (
                    "exg_min",
                    "exg_max",
                    "hue_min",
                    "hue_max",
                    "saturation_min",
                    "saturation_max",
                    "brightness_min",
                    "brightness_max",
                    "invert_hue",
                )
            },
            "min_detection_area_percent": thresholds["min_detection_area_percent"],
            "min_detection_area_pixels": min_area,
            "max_detections": max_detections,
            "u16_to_u8": "linear value * 255 / 65535, no histogram stretch",
        },
        "protocols": {
            "a_vegetation": {
                "name": report.PROTOCOL_A_NAME,
                "role": "primary",
                "ground_truth": "any plant class (maize + all weeds) vs background",
            },
            "b_weeds": {
                "name": report.PROTOCOL_B_NAME,
                "role": "diagnostic",
                "ground_truth": "weed classes only; maize is a non-target",
            },
        },
        "algorithms": algorithm_rows,
        "caveats": report.CAVEATS,
        "citations": {
            "owl_software": [report.COLEMAN_2022, report.COLEMAN_2023],
            "dataset": [report.CELIKKAN_2025],
        },
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate default OWL colour algorithms on WeedsGalore. "
            "Reports protocol A (vegetation vs background, primary) and "
            "protocol B (weeds-only, diagnostic). No single accuracy number."
        )
    )
    parser.add_argument("--dataset", default="weedsgalore", choices=["weedsgalore"])
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
        help="Official WeedsGalore split. Headline numbers must use test.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/weedsgalore-dataset"),
        help="Extracted official annotated package (not committed to git)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="OWL config file (default: config/GENERAL_CONFIG.ini)",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(DEFAULT_ALGORITHMS),
        help="Colour algorithms to run (default: exg nexg hsv exhsv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results"),
        help="Directory for color_eval.json and color_eval.md",
    )
    parser.add_argument(
        "--owl-tag",
        default=DEFAULT_OWL_TAG,
        help="Software tag recorded in the report",
    )
    parser.add_argument(
        "--owl-sha",
        default=DEFAULT_OWL_SHA,
        help="Software commit SHA recorded in the report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset != "weedsgalore":
        raise SystemExit(f"Unsupported dataset {args.dataset}")
    if args.split != "test":
        print(
            f"WARNING: split is {args.split!r}. Headline numbers for this "
            "harness must come from the official test split. Val may be used "
            "only for a clearly labelled appendix.",
            file=sys.stderr,
        )
    result = evaluate(
        data_root=args.data_root,
        split=args.split,
        algorithms=tuple(args.algorithms),
        config_path=args.config,
        owl_tag=args.owl_tag,
        owl_sha=args.owl_sha,
    )
    json_path, md_path = report.write_report(result, args.output_dir)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        "Read both Protocol A (primary) and Protocol B (diagnostic). "
        "There is no single accuracy number."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
