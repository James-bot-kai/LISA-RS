#!/usr/bin/env python3
"""Stable launcher for LISA-RS training recipes.

DeepSpeed appends ``--local_rank`` to this process.  All unrecognized options
are forwarded unchanged to the selected recipe.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TRAIN_VARIANTS = {
    "full": ("utils.LISA_4C.train_spca", "LISA-RS full model (paper default)"),
    "baseline-rgb": ("utils.LISA_4C.train_base_lisa", "original three-channel LISA"),
    "baseline-rgbnir": ("utils.LISA_4C.train_base_4ch", "naive four-channel LISA"),
    "ablation-ssn": ("utils.LISA_4C.train_abl_ssn", "side spectral network only"),
    "ablation-spca": ("utils.LISA_4C.train_abl_spca", "SSN + SPCA"),
    "ablation-mssb": ("utils.LISA_4C.train_abl_mssb", "SSN + SPCA + MSSB"),
    "ablation-zgfm": ("utils.LISA_4C.train_abl_zgfm", "SSN + SPCA + MSSB + ZGFM"),
    "fusion-early": ("utils.LISA_4C.train_spca_fusion_early", "experimental early fusion"),
    "fusion-k2": ("utils.LISA_4C.train_spca_fusion_k2", "experimental K=2 fusion"),
    "fusion-k8": ("utils.LISA_4C.train_spca_fusion_k8", "experimental K=8 fusion"),
    "fusion-late": ("utils.LISA_4C.train_spca_fusion_late", "experimental late fusion"),
    "optimized": ("utils.LISA_4C.train_optimized", "experimental fine-tuning recipe"),
}


def _print_help() -> None:
    print(
        "Usage: deepspeed scripts/train.py --variant VARIANT [recipe options]\n"
        "       python scripts/train.py --list-variants\n\n"
        "Pass --help together with --variant to see that recipe's options."
    )


def _print_variants() -> None:
    width = max(map(len, TRAIN_VARIANTS))
    for name, (_, description) in TRAIN_VARIANTS.items():
        print(f"{name:<{width}}  {description}")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=TRAIN_VARIANTS)
    parser.add_argument("--list-variants", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    launcher_args, recipe_args = parser.parse_known_args(argv)

    if launcher_args.list_variants:
        _print_variants()
        return
    if launcher_args.variant is None:
        _print_help()
        if not launcher_args.help:
            raise SystemExit("error: --variant is required")
        return
    if launcher_args.help:
        recipe_args.append("--help")

    module_name = TRAIN_VARIANTS[launcher_args.variant][0]
    module = importlib.import_module(module_name)
    module.main(recipe_args)


if __name__ == "__main__":
    main()
