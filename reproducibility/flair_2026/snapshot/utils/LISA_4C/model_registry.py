"""Model architectures available to standalone evaluation tools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelVariant:
    module: str
    class_name: str
    sam_channels: int
    sam_in_channels: int | None
    has_spca: bool
    display_name: str


MODEL_VARIANTS = {
    "baseline-rgb": ModelVariant(
        "model.LISA", "LISAForCausalLM", 3, None, False, "LISA-RGB"
    ),
    "baseline-rgbnir": ModelVariant(
        "model.LISAbaseline4ch", "LISAForCausalLM", 4, None, False, "LISA-RGBNIR"
    ),
    "ablation-ssn": ModelVariant(
        "model.LISA_4C_abl_ssn", "LISAForCausalLMSSNOnly", 4, 4, False, "LISA-RS-SSN"
    ),
    "ablation-spca": ModelVariant(
        "model.LISA_4C_abl_spca", "LISAForCausalLMSPCA", 4, 4, True, "LISA-RS-SPCA"
    ),
    "ablation-mssb": ModelVariant(
        "model.LISA_4C_abl_mssb", "LISAForCausalLMMSSB", 4, 4, True, "LISA-RS-MSSB"
    ),
    "ablation-zgfm": ModelVariant(
        "model.LISA_4C_abl_zgfm", "LISAForCausalLMZGFM", 4, 4, True, "LISA-RS-ZGFM"
    ),
    "full": ModelVariant(
        "model.LISA_4C", "LISAForCausalLM", 4, 4, True, "LISA-RS"
    ),
    "spectral-pair": ModelVariant(
        "model.LISA_4C", "LISAForCausalLM", 4, 2, True,
        "LISA-RS-RedNIR",
    ),
    "fusion-early": ModelVariant(
        "model.LISA_4C_fusion_early", "LISAForCausalLMFusionEarly", 4, 4, True,
        "LISA-RS-Fusion-Early",
    ),
    "fusion-k2": ModelVariant(
        "model.LISA_4C_fusion_k2", "LISAForCausalLMFusionK2", 4, 4, True,
        "LISA-RS-Fusion-K2",
    ),
    "fusion-k8": ModelVariant(
        "model.LISA_4C_fusion_k8", "LISAForCausalLMFusionK8", 4, 4, True,
        "LISA-RS-Fusion-K8",
    ),
    "fusion-late": ModelVariant(
        "model.LISA_4C_fusion_late", "LISAForCausalLMFusionLate", 4, 4, True,
        "LISA-RS-Fusion-Late",
    ),
    "optimized": ModelVariant(
        "model.LISA_4C", "LISAForCausalLM", 4, 4, True, "LISA-RS-Optimized"
    ),
}

MODEL_ALIASES = {
    "baseline_3ch": "baseline-rgb",
    "baseline_4ch": "baseline-rgbnir",
    "lisa_4c": "full",
}


def model_variant_choices(include_aliases: bool = True) -> tuple[str, ...]:
    choices = list(MODEL_VARIANTS)
    if include_aliases:
        choices.extend(MODEL_ALIASES)
    return tuple(choices)


def get_model_variant(name: str) -> ModelVariant:
    canonical_name = MODEL_ALIASES.get(name, name)
    try:
        return MODEL_VARIANTS[canonical_name]
    except KeyError as exc:
        raise ValueError(f"unsupported model variant: {name}") from exc
