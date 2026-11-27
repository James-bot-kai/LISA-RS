"""Portable defaults shared by command-line entry points."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_MODEL = os.getenv("LISA_RS_BASE_MODEL", "xinlai/LISA-7B-v1")
DEFAULT_VISION_TOWER = os.getenv(
    "LISA_RS_VISION_TOWER", "openai/clip-vit-large-patch14-336"
)
DEFAULT_SAM_CHECKPOINT = os.getenv(
    "LISA_RS_SAM_CHECKPOINT",
    str(PROJECT_ROOT / "weights" / "sam_vit_h_4b8939.pth"),
)
DEFAULT_RUN_DIR = os.getenv("LISA_RS_RUN_DIR", str(PROJECT_ROOT / "runs"))
DEFAULT_OUTPUT_DIR = os.getenv("LISA_RS_OUTPUT_DIR", str(PROJECT_ROOT / "outputs"))

# Counterfactual auxiliary-band inputs used to isolate the information carried
# by aligned NIR from the capacity added by a four-channel architecture.
NIR_CONTROL_MODES = ("real", "mean", "zero", "red-copy", "shuffled")


def parse_rgb_indices(value) -> tuple[int, int, int]:
    """Parse the source-image RGB channel order used by CLI arguments."""

    if isinstance(value, str):
        try:
            indices = tuple(int(part.strip()) for part in value.split(","))
        except ValueError as exc:
            raise ValueError("RGB indices must be comma-separated integers") from exc
    else:
        indices = tuple(int(index) for index in value)
    if len(indices) != 3 or len(set(indices)) != 3 or any(index not in range(4) for index in indices):
        raise ValueError("RGB indices must be three distinct values chosen from 0,1,2,3")
    return indices


def add_bool_argument(parser, name: str, *, default: bool, help: str):
    """Add explicit enable/disable flags while preserving old CLI names."""

    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help)
    group.add_argument(
        f"--no_{name}",
        f"--no-{name.replace('_', '-')}",
        dest=dest,
        action="store_false",
        help=f"disable: {help}",
    )
    parser.set_defaults(**{dest: default})
    return group
