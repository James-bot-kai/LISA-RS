"""Training entry point with the side network restricted to red and NIR."""

from __future__ import annotations

import sys

from utils.LISA_4C.train_spca import main as train_main


def main(args=None):
    forwarded = sys.argv[1:] if args is None else list(args)
    if "--sam_in_channels" in forwarded:
        raise ValueError("spectral-pair fixes --sam_in_channels to 2")
    train_main(["--sam_in_channels", "2", *forwarded])


if __name__ == "__main__":
    main()
