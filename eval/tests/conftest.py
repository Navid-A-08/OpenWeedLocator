# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Make eval/ and the repository root importable when running pytest eval/tests."""

from __future__ import annotations

import sys
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EVAL_DIR.parent
for path in (str(_REPO_ROOT), str(_EVAL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)
