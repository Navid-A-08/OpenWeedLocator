# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Write JSON and Markdown evaluation reports.

The report always includes both named protocols, box metrics at IoU 0.3 and
0.5, and pixel metrics. It does not lead with a single accuracy number, and
it does not present Coleman et al. (2022) field means as results of this fork.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROTOCOL_A_NAME = "A. Vegetation vs background (primary / fair test of colour methods)"
PROTOCOL_B_NAME = "B. Weeds-only (diagnostic of the known in-crop green-on-green failure)"

COLEMAN_2022 = (
    "Coleman, G., Salter, W. and Walsh, M. (2022). OpenWeedLocator (OWL): an "
    "open-source, low-cost device for fallow weed detection. Scientific Reports, "
    "12(1), 170. https://doi.org/10.1038/s41598-021-03858-9"
)
COLEMAN_2023 = (
    "Coleman, G.R.Y., Macintyre, A., Walsh, M.J. and Salter, W.T. (2023). "
    "Investigating image-based fallow weed detection performance on Raphanus "
    "sativus and Avena sativa at speeds up to 30 km h\u207b\u00b9. Computers and "
    "Electronics in Agriculture, 215, 108419. "
    "https://doi.org/10.1016/j.compag.2023.108419"
)
CELIKKAN_2025 = (
    "Celikkan, E., Kunzmann, T., Yeskaliyev, Y., Itzerott, S., Klein, N. and "
    "Herold, M. (2025). WeedsGalore: A Multispectral and Multitemporal "
    "UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize "
    "Fields. In Proceedings of the Winter Conference on Applications of "
    "Computer Vision (WACV), pp. 4767\u20134777. "
    "https://doi.org/10.1109/wacv61041.2025.00467"
)

CAVEATS = [
    (
        "Domain shift. WeedsGalore is UAV, in-crop maize imagery from one field "
        "near Potsdam, Germany (~2.5 mm/pixel, 5 m flight height). OWL colour "
        "algorithms were validated on ground-vehicle fallow imagery in Australia. "
        "These numbers are not a field trial and are not a reproduction of the "
        "2022 or 2023 OWL papers."
    ),
    (
        "Colour methods detect green vegetation, not weed species. Protocol A "
        "(vegetation vs background) is the fair / primary test of the default "
        "thresholds. Protocol B (weeds only, maize as a non-target) is a "
        "diagnostic of the known in-crop green-on-green failure. Do not headline "
        "the weeds-only score as weed-detection accuracy."
    ),
    (
        "Do not compare these figures with the 2022 field means (mean precision "
        "78.8% and mean recall 52.2% over seven fallow transects in New South "
        "Wales, for four colour algorithms). Those are the original authors' "
        "field results, from a different camera, height, speed, continent, and "
        "fallow setting. They are cited only as literature context."
    ),
    (
        "Default OWL settings are used, including MAX_DETECTIONS = 50 (stated "
        "in every table) and min_detection_area_percent applied at each tile's "
        "native resolution. WeedsGalore tiles often contain more than 50 "
        "instances; the cap can hide recall on dense tiles. Thresholds were "
        "not tuned on the test split."
    ),
    (
        "RGB only: red-edge and NIR bands are not used. Tiles are not resized "
        "to the OWL camera resolution (1456\u00d71088). FrameReader's live-path "
        "resize and camera crop are intentionally not applied."
    ),
    (
        "WeedsGalore images and labels are CC BY 4.0 and are not part of this "
        "repository's MIT-licensed software. They were not committed to git."
    ),
]


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _fmt_prf(block: dict[str, Any], *, iou: bool = False) -> str:
    parts = [
        f"P {_pct(block['precision'])}",
        f"R {_pct(block['recall'])}",
        f"F1 {_pct(block['f1'])}",
        f"(TP {block['tp']}, FP {block['fp']}, FN {block['fn']})",
    ]
    if iou:
        parts.insert(3, f"IoU {_pct(block['iou'])}")
    return " ".join(parts)


def _algorithm_table(algorithms: list[dict[str, Any]], protocol_key: str) -> str:
    lines = [
        "| Algorithm | Box IoU 0.3 P / R / F1 | Box IoU 0.5 P / R / F1 | Pixel P / R / F1 / IoU | MAX_DETECTIONS |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in algorithms:
        proto = row["protocols"][protocol_key]
        box03 = proto["box_iou_0_3"]
        box05 = proto["box_iou_0_5"]
        pix = proto["pixel"]
        lines.append(
            "| {alg} | {b3} | {b5} | {px} | {cap} |".format(
                alg=row["algorithm"],
                b3="{:.3f} / {:.3f} / {:.3f}".format(
                    box03["precision"], box03["recall"], box03["f1"]
                ),
                b5="{:.3f} / {:.3f} / {:.3f}".format(
                    box05["precision"], box05["recall"], box05["f1"]
                ),
                px="{:.3f} / {:.3f} / {:.3f} / {:.3f}".format(
                    pix["precision"], pix["recall"], pix["f1"], pix["iou"]
                ),
                cap=row["max_detections"],
            )
        )
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    owl = report["owl"]
    cfg = report["config"]
    lines = [
        "# Colour-pipeline evaluation on WeedsGalore",
        "",
        "This is a software evaluation of default OWL colour algorithms on a",
        "public UAV maize dataset. It is **not** a field trial, **not** a new",
        "weed-detection platform, and **not** a single accuracy score.",
        "",
        "Both named protocols below must be read together. Protocol A is the",
        "fair / primary test. Protocol B is a diagnostic only.",
        "",
        "## Caveats",
        "",
    ]
    for item in report.get("caveats", CAVEATS):
        lines.append(f"- {item}")
        lines.append("")
    lines.extend(
        [
            "## Dataset and software",
            "",
            f"- Dataset: {ds['name']}",
            f"- License: {ds['license_name']} (not MIT; images are not in git)",
            f"- Official pages: {', '.join(ds['official_pages'])}",
            f"- Split: official **{ds['split']}** split only ({ds['image_count']} tiles, "
            f"{ds['image_width']}\u00d7{ds['image_height']}, RGB only)",
            f"- OWL software: {owl['tag']} (commit `{owl['sha']}`)",
            f"- Algorithms: {', '.join(row['algorithm'] for row in report['algorithms'])}",
            f"- Default thresholds from `{cfg['config_path']}` section `{cfg['section']}` "
            f"(Sensitivity.active = {cfg['sensitivity_active']})",
            f"- min_detection_area_percent = {cfg['min_detection_area_percent']} "
            f"(at {ds['image_width']}\u00d7{ds['image_height']}, this is "
            f"{cfg['min_detection_area_pixels']} pixels)",
            f"- MAX_DETECTIONS = {cfg['max_detections']} (upstream default, unchanged)",
            f"- 16-bit WeedsGalore RGB bands are linearly mapped to 8-bit "
            f"({cfg['u16_to_u8']}).",
            f"- {ds['notes']}",
            "",
            "Ground-truth instance counts on this split (context for the "
            "MAX_DETECTIONS cap and the area threshold, not a headline metric):",
            "",
            f"- Protocol A (vegetation) instances: {ds['protocol_a_instances']} "
            f"({ds['protocol_a_instances_below_area']} with pixel area "
            f"\u2264 {cfg['min_detection_area_pixels']})",
            f"- Protocol B (weeds only) instances: {ds['protocol_b_instances']} "
            f"({ds['protocol_b_instances_below_area']} with pixel area "
            f"\u2264 {cfg['min_detection_area_pixels']})",
            f"- Test tiles with more than {cfg['max_detections']} vegetation instances: "
            f"{ds['tiles_over_max_detections_a']}",
            f"- Test tiles with more than {cfg['max_detections']} weed instances: "
            f"{ds['tiles_over_max_detections_b']}",
            "",
            f"## {PROTOCOL_A_NAME}",
            "",
            "Ground truth: any plant class (maize + all weeds) vs soil/background.",
            "This is what default colour thresholds are designed to find.",
            "",
            _algorithm_table(report["algorithms"], "a_vegetation"),
            "",
            f"## {PROTOCOL_B_NAME}",
            "",
            "Ground truth: weed classes only. Maize counts as a non-target, so a",
            "green maize plant that the colour algorithm flags is a false positive",
            "here. Report this protocol; do not sell it as the main result.",
            "",
            _algorithm_table(report["algorithms"], "b_weeds"),
            "",
            "## Per-algorithm counts",
            "",
        ]
    )
    for row in report["algorithms"]:
        lines.append(f"### `{row['algorithm']}`")
        lines.append("")
        if row.get("notes"):
            lines.append(row["notes"])
            lines.append("")
        for key, title in (
            ("a_vegetation", "Protocol A"),
            ("b_weeds", "Protocol B"),
        ):
            proto = row["protocols"][key]
            lines.append(f"- {title} box IoU 0.3: {_fmt_prf(proto['box_iou_0_3'])}")
            lines.append(f"- {title} box IoU 0.5: {_fmt_prf(proto['box_iou_0_5'])}")
            lines.append(f"- {title} pixel: {_fmt_prf(proto['pixel'], iou=True)}")
        lines.append("")
    lines.extend(
        [
            "## Thresholds used (default / medium preset, not test-tuned)",
            "",
            "```",
            json.dumps(cfg["thresholds"], indent=2),
            "```",
            "",
            "## Citations",
            "",
            "Cite the original OWL papers if you use this software:",
            "",
            f"- {COLEMAN_2022}",
            f"- {COLEMAN_2023}",
            "",
            "Cite WeedsGalore if you use this evaluation or the dataset:",
            "",
            f"- {CELIKKAN_2025}",
            "",
            "The 2022 field means are the original authors' results. They are not",
            "results from this fork.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "color_eval.json"
    md_path = output_dir / "color_eval.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
