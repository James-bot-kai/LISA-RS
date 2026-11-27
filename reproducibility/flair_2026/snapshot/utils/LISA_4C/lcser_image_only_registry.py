"""Opt-in registry hook for the compute-gated LC-SER image-only ablation."""

from __future__ import annotations

from utils.LISA_4C.model_registry import (
    MODEL_VARIANTS,
    REQUIRED_CHECKPOINT_KEY_FRAGMENTS,
    ModelVariant,
)


VARIANT_NAME = "lc-ser-image-only"
VARIANT = ModelVariant(
    "model.LISA_LCSER_IMAGE_ONLY",
    "ImageOnlyLCSERForCausalLM",
    4,
    2,
    False,
    "LISA-LC-SER-ImageOnly",
)
REQUIRED_TENSORS = (
    "visual_model.image_encoder.side_network.stem.0.weight",
    "visual_model.image_encoder.side_network.final_proj.weight",
    "visual_model.image_encoder.fusion_modules.0.spatial_gate.weight",
    "visual_model.image_encoder.fusion_modules.0.query_gate.weight",
    "visual_model.image_encoder.fusion_modules.0.residual_proj.weight",
)

# ``constant_query`` is an immutable deterministic buffer, not a learned
# tensor.  The compact trainable-only checkpoint intentionally omits it and
# the model constructor recreates it exactly for evaluation.  Its invariance
# and non-trainable status are covered by the separate tensor audit.


def register_lcser_image_only() -> None:
    existing = MODEL_VARIANTS.get(VARIANT_NAME)
    if existing is not None and existing != VARIANT:
        raise RuntimeError(f"conflicting model registration for {VARIANT_NAME}")
    MODEL_VARIANTS[VARIANT_NAME] = VARIANT
    REQUIRED_CHECKPOINT_KEY_FRAGMENTS[VARIANT_NAME] = REQUIRED_TENSORS
