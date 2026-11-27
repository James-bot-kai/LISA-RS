"""Training entry point for the capacity-matched image-only LC-SER ablation."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.LISA_LCSER_IMAGE_ONLY import ImageOnlyLCSERForCausalLM
from utils.LISA_4C.train_spca import main as train_main


def main(args=None):
    forwarded = sys.argv[1:] if args is None else list(args)
    if "--sam_in_channels" in forwarded:
        raise ValueError(
            "image-only LC-SER fixes --sam_in_channels to the red/NIR treatment contract"
        )
    train_main(
        ["--sam_in_channels", "2", *forwarded],
        model_class=ImageOnlyLCSERForCausalLM,
    )


if __name__ == "__main__":
    main()
