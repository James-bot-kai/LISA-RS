"""Binary mask losses shared by the LISA-RS model variants."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _flatten_valid(inputs: torch.Tensor, targets: torch.Tensor):
    if inputs.shape != targets.shape:
        raise ValueError(f"mask shapes differ: {inputs.shape} != {targets.shape}")
    logits = inputs.flatten(1)
    targets = targets.flatten(1)
    valid = targets >= 0
    targets = targets.clamp(0, 1)
    return logits, targets, valid


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale: float = 1000.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute Dice loss; negative target values mark ignored pixels."""

    logits, targets, valid = _flatten_valid(inputs, targets)
    probabilities = logits.sigmoid()
    valid = valid.to(probabilities.dtype)

    scaled_probabilities = probabilities / scale
    numerator = 2 * (scaled_probabilities * targets * valid).sum(-1)
    denominator = (scaled_probabilities * valid).sum(-1) + (
        targets / scale * valid
    ).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    return loss.sum() / (num_masks + 1e-8)


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
) -> torch.Tensor:
    """Compute per-mask BCE; negative target values mark ignored pixels."""

    logits, targets, valid = _flatten_valid(inputs, targets)
    pixel_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    valid = valid.to(pixel_loss.dtype)
    valid_pixels = valid.sum(-1)
    per_mask = (pixel_loss * valid).sum(-1) / valid_pixels.clamp_min(1)
    per_mask = torch.where(valid_pixels > 0, per_mask, torch.zeros_like(per_mask))
    return per_mask.sum() / (num_masks + 1e-8)
