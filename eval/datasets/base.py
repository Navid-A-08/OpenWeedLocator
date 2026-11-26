# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Shared dataset types for the evaluation harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in OpenCV / OWL ``[x, y, w, h]`` pixel format."""

    x: int
    y: int
    w: int
    h: int
    class_id: Optional[int] = None
    instance_id: Optional[int] = None
    pixel_area: Optional[int] = None

    def as_xywh(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass(frozen=True)
class DatasetSpec:
    """Public description of a dataset used in a report (not a license claim)."""

    name: str
    license_name: str
    official_pages: tuple[str, ...]
    citation: str
    image_size: tuple[int, int]
    notes: str


@dataclass
class Sample:
    """One evaluation tile at native resolution."""

    sample_id: str
    image_bgr: np.ndarray  # uint8 HWC, BGR, native resolution
    semantic: np.ndarray  # uint8 HW class ids
    instance: Optional[np.ndarray]  # uint8/uint16 HW instance ids, 0 = background
    boxes: list[Box] = field(default_factory=list)
    source_paths: dict[str, Path] = field(default_factory=dict)
