"""Capacity-matched image-only routing ablation for LC-SER.

This ablation keeps the spectral encoder, spatial gate, query projection,
residual projection, and all parameter shapes unchanged.  It replaces the
language-derived mask query with the same fixed unit-norm vector for every
sample, so any difference from LC-SER isolates query conditioning rather than
nominal router capacity.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .LISA_LCSER import (
    LCSERForCausalLM,
    LCSERLisaModel,
    LanguageConditionedSpectralRouter,
)


class ConstantQuerySpectralRouter(LanguageConditionedSpectralRouter):
    """Use one immutable query while retaining LC-SER's exact parameters."""

    def __init__(self, embedding_dim: int = 256, initial_gate_bias: float = -3.0):
        super().__init__(
            embedding_dim=embedding_dim,
            initial_gate_bias=initial_gate_bias,
        )
        self.register_buffer(
            "constant_query",
            torch.full(
                (embedding_dim,),
                1.0 / math.sqrt(float(embedding_dim)),
                dtype=torch.float32,
            ),
            persistent=True,
        )

    @classmethod
    def from_language_router(
        cls, router: LanguageConditionedSpectralRouter
    ) -> "ConstantQuerySpectralRouter":
        """Create the intervention without changing weights or the RNG stream."""

        if not isinstance(router, LanguageConditionedSpectralRouter):
            raise TypeError("expected a LanguageConditionedSpectralRouter")
        cuda_devices = sorted(
            {
                parameter.device.index
                for parameter in router.parameters()
                if parameter.is_cuda and parameter.device.index is not None
            }
        )
        # Constructing a second nn.Module normally advances the RNG and would
        # make later stochastic training differ for reasons other than the
        # query intervention.  fork_rng restores both CPU and relevant CUDA
        # streams when construction finishes.
        with torch.random.fork_rng(devices=cuda_devices):
            replacement = cls(embedding_dim=router.embedding_dim)
        reference = next(router.parameters())
        replacement.to(device=reference.device, dtype=reference.dtype)
        incompatible = replacement.load_state_dict(router.state_dict(), strict=False)
        if tuple(incompatible.missing_keys) != ("constant_query",) or (
            incompatible.unexpected_keys
        ):
            raise RuntimeError(
                "failed to copy the LC-SER router into the fixed-query intervention: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        replacement.train(router.training)
        return replacement

    def forward(
        self,
        rgb_embedding: torch.Tensor,
        spectral_embedding: torch.Tensor,
        query_embedding: torch.Tensor,
    ) -> torch.Tensor:
        constant = self.constant_query.to(
            device=query_embedding.device,
            dtype=query_embedding.dtype,
        ).unsqueeze(0).expand(query_embedding.shape[0], -1)
        return super().forward(rgb_embedding, spectral_embedding, constant)


class ImageOnlyLCSERLisaModel(LCSERLisaModel):
    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)
        encoder = self.visual_model.image_encoder
        language_router = encoder.router
        encoder.fusion_modules = nn.ModuleList(
            [ConstantQuerySpectralRouter.from_language_router(language_router)]
        )
        encoder.fusion_modules.train()
        for parameter in encoder.fusion_modules.parameters():
            parameter.requires_grad = True


class ImageOnlyLCSERForCausalLM(LCSERForCausalLM):
    """LC-SER with a fixed non-language router query."""

    lisa_model_class = ImageOnlyLCSERLisaModel


LISAForCausalLM = ImageOnlyLCSERForCausalLM
