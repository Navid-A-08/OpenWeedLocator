# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Synthetic box and mask tests with known precision, recall, and F1."""

from __future__ import annotations

import numpy as np
import pytest

import metrics


def test_identical_boxes_iou_is_one():
    box = (10, 20, 30, 40)
    assert metrics.box_iou(box, box) == pytest.approx(1.0)


def test_no_overlap_iou_is_zero():
    assert metrics.box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_iou_exactly_one_half():
    # 3x3 and a 1-pixel horizontal shift: intersection 6, union 12, IoU 0.5.
    assert metrics.box_iou((0, 0, 3, 3), (1, 0, 3, 3)) == pytest.approx(0.5)


def test_zero_area_box_iou_is_zero():
    assert metrics.box_iou((0, 0, 0, 10), (0, 0, 5, 5)) == 0.0


def test_match_exact_boxes_all_true_positives():
    boxes = [(0, 0, 10, 10), (20, 20, 8, 8)]
    tp, fp, fn = metrics.match_boxes(boxes, boxes, 0.5)
    assert (tp, fp, fn) == (2, 0, 0)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == pytest.approx(1.0)
    assert scores.recall == pytest.approx(1.0)
    assert scores.f1 == pytest.approx(1.0)


def test_iou_threshold_boundary_is_inclusive():
    pred = [(0, 0, 3, 3)]
    gt = [(1, 0, 3, 3)]  # IoU == 0.5
    assert metrics.match_boxes(pred, gt, 0.5) == (1, 0, 0)
    assert metrics.match_boxes(pred, gt, 0.3) == (1, 0, 0)
    # Just under 0.5: 5x2 shifted by 2 -> inter 6, union 14, IoU ~0.429
    pred2 = [(0, 0, 5, 2)]
    gt2 = [(2, 0, 5, 2)]
    assert metrics.box_iou(pred2[0], gt2[0]) == pytest.approx(6 / 14)
    assert metrics.match_boxes(pred2, gt2, 0.3) == (1, 0, 0)
    assert metrics.match_boxes(pred2, gt2, 0.5) == (0, 1, 1)


def test_extra_prediction_is_false_positive():
    pred = [(0, 0, 10, 10), (50, 50, 4, 4)]
    gt = [(0, 0, 10, 10)]
    tp, fp, fn = metrics.match_boxes(pred, gt, 0.5)
    assert (tp, fp, fn) == (1, 1, 0)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == pytest.approx(0.5)
    assert scores.recall == pytest.approx(1.0)
    assert scores.f1 == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_missed_ground_truth_is_false_negative():
    pred = [(0, 0, 10, 10)]
    gt = [(0, 0, 10, 10), (40, 40, 6, 6)]
    tp, fp, fn = metrics.match_boxes(pred, gt, 0.5)
    assert (tp, fp, fn) == (1, 0, 1)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == pytest.approx(1.0)
    assert scores.recall == pytest.approx(0.5)


def test_greedy_matching_is_one_to_one():
    # Both predictions overlap the same GT above 0.5; only one can be a TP.
    gt = [(0, 0, 10, 10)]
    pred = [(0, 0, 10, 10), (1, 1, 10, 10)]
    tp, fp, fn = metrics.match_boxes(pred, gt, 0.5)
    assert (tp, fp, fn) == (1, 1, 0)


def test_empty_predictions_and_empty_gt():
    assert metrics.match_boxes([], [], 0.5) == (0, 0, 0)
    scores = metrics.prf_from_counts(0, 0, 0)
    assert scores.precision == 1.0
    assert scores.recall == 1.0
    assert scores.f1 == 1.0


def test_empty_predictions_with_ground_truth():
    tp, fp, fn = metrics.match_boxes([], [(0, 0, 4, 4)], 0.5)
    assert (tp, fp, fn) == (0, 0, 1)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == 0.0
    assert scores.recall == 0.0


def test_predictions_against_empty_ground_truth():
    tp, fp, fn = metrics.match_boxes([(0, 0, 4, 4)], [], 0.5)
    assert (tp, fp, fn) == (0, 1, 0)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == 0.0
    assert scores.recall == 0.0


def test_pixel_metrics_known_overlap():
    pred = np.zeros((4, 4), dtype=bool)
    gt = np.zeros((4, 4), dtype=bool)
    pred[:2, :3] = True  # 6 pixels
    gt[:3, :2] = True  # 6 pixels
    # intersection 2x2 = 4; fp = 2; fn = 2
    tp, fp, fn = metrics.pixel_confusion(pred, gt)
    assert (tp, fp, fn) == (4, 2, 2)
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == pytest.approx(4 / 6)
    assert scores.recall == pytest.approx(4 / 6)
    assert metrics.pixel_iou(tp, fp, fn) == pytest.approx(4 / 8)


def test_pixel_all_true_negatives_is_perfect():
    pred = np.zeros((3, 3), dtype=bool)
    gt = np.zeros((3, 3), dtype=bool)
    tp, fp, fn = metrics.pixel_confusion(pred, gt)
    assert (tp, fp, fn) == (0, 0, 0)
    assert metrics.pixel_iou(tp, fp, fn) == 1.0
    scores = metrics.prf_from_counts(tp, fp, fn)
    assert scores.precision == 1.0
    assert scores.recall == 1.0


def test_accumulator_is_micro_average():
    acc = metrics.CountAccumulator()
    acc.add(1, 1, 0)
    acc.add(1, 0, 1)
    scores = acc.prf()
    assert (scores.tp, scores.fp, scores.fn) == (2, 1, 1)
    assert scores.precision == pytest.approx(2 / 3)
    assert scores.recall == pytest.approx(2 / 3)


def test_reject_invalid_iou_threshold():
    with pytest.raises(ValueError):
        metrics.match_boxes([], [], 0.0)
