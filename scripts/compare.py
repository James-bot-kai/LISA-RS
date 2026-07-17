#!/usr/bin/env python3
"""Export aligned predictions for registered LISA/LISA-RS variants."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.LISA_4C.infer_align_csv import main  # noqa: E402


if __name__ == "__main__":
    main()
