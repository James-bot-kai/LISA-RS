"""Initialization policies for expanding an RGB patch embedding to RGB+NIR."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


NIR_KERNEL_INITIALIZATIONS = ("red", "mean", "zero", "random")


def initialize_nir_kernel(
    nir_weight: torch.Tensor,
    rgb_weight: torch.Tensor,
    mode: str,
) -> None:
    """Initialize the added input-channel kernel in place.

    Args:
        nir_weight: Target tensor shaped ``[out_channels, 1, kh, kw]``.
        rgb_weight: Pretrained RGB tensor shaped ``[out_channels, 3, kh, kw]``.
        mode: ``red``, ``mean``, ``zero``, or ``random``.
    """

    if mode not in NIR_KERNEL_INITIALIZATIONS:
        raise ValueError(
            f"unsupported NIR kernel initialization {mode!r}; "
            f"expected one of {NIR_KERNEL_INITIALIZATIONS}"
        )
    if nir_weight.ndim != 4 or nir_weight.shape[1] != 1:
        raise ValueError(f"NIR kernel must have one input channel, got {nir_weight.shape}")
    if rgb_weight.ndim != 4 or rgb_weight.shape[1] != 3:
        raise ValueError(f"RGB kernel must have three input channels, got {rgb_weight.shape}")
    if nir_weight.shape[0] != rgb_weight.shape[0] or nir_weight.shape[2:] != rgb_weight.shape[2:]:
        raise ValueError(
            f"NIR and RGB kernel dimensions are incompatible: "
            f"{nir_weight.shape} vs {rgb_weight.shape}"
        )

    with torch.no_grad():
        if mode == "red":
            nir_weight.copy_(rgb_weight[:, :1])
        elif mode == "mean":
            nir_weight.copy_(rgb_weight.mean(dim=1, keepdim=True))
        elif mode == "zero":
            nir_weight.zero_()
        else:
            nn.init.kaiming_uniform_(nir_weight, a=math.sqrt(5))
