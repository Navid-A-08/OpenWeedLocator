# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Detection and pixel metrics used by the colour-pipeline evaluation harness.

All rates are micro-averaged from raw TP / FP / FN counts. There is no
single "accuracy" number. Box matching is greedy one-to-one by descending
IoU. An assignment counts as a true positive when IoU >= the threshold
(0.3 or 0.5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

XYWH = Sequence[float]


def box_iou(a: XYWH, b: XYWH) -> float:
    """IoU of two boxes in ``[x, y, w, h]`` format."""
    ax, ay, aw, ah = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    bx, by, bw, bh = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_boxes(
    pred_boxes: Sequence[XYWH],
    gt_boxes: Sequence[XYWH],
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Greedy one-to-one matching. Returns ``(tp, fp, fn)``."""
    if iou_threshold <= 0 or iou_threshold > 1:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_pred == 0:
        return (0, 0, n_gt)
    if n_gt == 0:
        return (0, n_pred, 0)

    pairs: list[tuple[float, int, int]] = []
    for i, pred in enumerate(pred_boxes):
        for j, gt in enumerate(gt_boxes):
            iou = box_iou(pred, gt)
            if iou >= iou_threshold:
                pairs.append((iou, i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    tp = 0
    for _, i, j in pairs:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
        tp += 1
    fp = n_pred - tp
    fn = n_gt - tp
    return (tp, fp, fn)


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    def as_dict(self) -> dict:
        return asdict(self)


def prf_from_counts(tp: int, fp: int, fn: int) -> PRF:
    """Precision / recall / F1 from raw counts.

    If there are no predictions (tp+fp == 0), precision is 1.0 when there
    are also no ground-truth positives, and 0.0 otherwise (no detections
    to support a non-empty ground-truth set). If there is no ground truth
    (tp+fn == 0), recall is 1.0 when there are also no predictions, and
    0.0 if predictions were made against an empty set.
    """
    if tp < 0 or fp < 0 or fn < 0:
        raise ValueError("tp, fp, and fn must be non-negative")
    if tp + fp == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return PRF(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


def pixel_confusion(
    pred_positive: np.ndarray,
    gt_positive: np.ndarray,
) -> tuple[int, int, int]:
    """Pixel-level ``(tp, fp, fn)`` for a binary positive class."""
    if pred_positive.shape != gt_positive.shape:
        raise ValueError(
            f"pred mask {pred_positive.shape} != gt mask {gt_positive.shape}"
        )
    pred = np.asarray(pred_positive, dtype=bool)
    gt = np.asarray(gt_positive, dtype=bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())
    return (tp, fp, fn)


def pixel_iou(tp: int, fp: int, fn: int) -> float:
    denom = tp + fp + fn
    if denom == 0:
        return 1.0
    return tp / denom


@dataclass
class CountAccumulator:
    """Running micro-average of TP / FP / FN."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, tp: int, fp: int, fn: int) -> None:
        self.tp += tp
        self.fp += fp
        self.fn += fn

    def prf(self) -> PRF:
        return prf_from_counts(self.tp, self.fp, self.fn)

    def iou(self) -> float:
        return pixel_iou(self.tp, self.fp, self.fn)

    def as_dict(self, include_iou: bool = False) -> dict:
        out = self.prf().as_dict()
        if include_iou:
            out["iou"] = self.iou()
        return out


def boxes_as_xywh(boxes: Iterable) -> list[tuple[int, int, int, int]]:
    """Accept ``Box`` objects or raw ``[x, y, w, h]`` sequences."""
    out: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if hasattr(box, "as_xywh"):
            x, y, w, h = box.as_xywh()
        else:
            x, y, w, h = box[0], box[1], box[2], box[3]
        out.append((int(x), int(y), int(w), int(h)))
    return out
