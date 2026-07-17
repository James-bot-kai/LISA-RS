#!/usr/bin/env python3
"""Evaluate any registered LISA/LISA-RS variant on the JSON RGB+NIR dataset."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.LISA_4C.test_set_inference import main  # noqa: E402


if __name__ == "__main__":
    main()
