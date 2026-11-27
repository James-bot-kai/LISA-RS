"""Language-Conditioned Spectral Evidence Router for LISA.

LC-SER keeps the SAM image encoder frozen and RGB-only.  A lightweight side
encoder receives physically explicit red/NIR evidence, while each projected
``[SEG]`` query controls a zero-initialized residual immediately before the SAM
mask decoder.  The module names intentionally retain ``side_network`` and
``fusion_modules`` so the existing audited training/checkpoint path can be
reused without silently changing optimizer coverage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .LISA_4C import LISAForCausalLM as SideTunedLISAForCausalLM
from .LISA_4C import LisaModel as SideTunedLisaModel


SAM_BAND_MEAN = (0.485, 0.456, 0.406, 0.449)
SAM_BAND_STD = (0.229, 0.224, 0.225, 0.226)


class ExplicitSpectralEvidenceEncoder(nn.Module):
    """Encode R, NIR, signed difference, and normalized DN contrast."""

    evidence_names = (
        "red_digital_number_proxy",
        "nir_digital_number_proxy",
        "nir_minus_red",
        "normalized_nir_red_contrast",
    )

    def __init__(self, output_dim: int = 256, denominator_epsilon: float = 1e-6):
        super().__init__()
        if output_dim < 32:
            raise ValueError("output_dim must be at least 32")
        if denominator_epsilon <= 0:
            raise ValueError("denominator_epsilon must be positive")
        self.output_dim = int(output_dim)
        self.denominator_epsilon = float(denominator_epsilon)
        self.register_buffer(
            "sam_band_mean",
            torch.tensor(SAM_BAND_MEAN, dtype=torch.float32).view(1, 4, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "sam_band_std",
            torch.tensor(SAM_BAND_STD, dtype=torch.float32).view(1, 4, 1, 1),
            persistent=True,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, output_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, output_dim),
            nn.GELU(),
        )
        self.multi_scale_spectral = nn.Sequential(
            nn.Conv2d(
                output_dim,
                output_dim,
                kernel_size=3,
                padding=1,
                groups=output_dim,
                bias=False,
            ),
            nn.GroupNorm(32, output_dim),
            nn.GELU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, output_dim),
            nn.GELU(),
        )
        self.final_proj = nn.Conv2d(output_dim, output_dim, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def explicit_evidence(self, normalized_rgbnir: torch.Tensor) -> torch.Tensor:
        if normalized_rgbnir.ndim != 4 or normalized_rgbnir.shape[1] != 4:
            raise ValueError(
                "LC-SER expects a BCHW tensor in canonical [R,G,B,NIR] order; "
                f"got {tuple(normalized_rgbnir.shape)}"
            )
        mean = self.sam_band_mean.to(
            device=normalized_rgbnir.device,
            dtype=normalized_rgbnir.dtype,
        )
        std = self.sam_band_std.to(
            device=normalized_rgbnir.device,
            dtype=normalized_rgbnir.dtype,
        )
        raw = normalized_rgbnir * std + mean
        red = raw[:, 0:1]
        nir = raw[:, 3:4]
        difference = nir - red
        denominator = red.abs() + nir.abs()
        normalized_contrast = torch.where(
            denominator > self.denominator_epsilon,
            difference / denominator.clamp_min(self.denominator_epsilon),
            torch.zeros_like(difference),
        )
        evidence = torch.cat((red, nir, difference, normalized_contrast), dim=1)
        # The dataset pads in normalized SAM space with exact zeros.  After
        # denormalization those locations would resemble mean-valued pixels;
        # explicitly zero them so the router cannot learn the pad rectangle.
        padded = normalized_rgbnir.abs().amax(dim=1, keepdim=True) == 0
        evidence = evidence.masked_fill(padded, 0)
        self.current_evidence_summary = {
            "red_mean": red.detach().float().mean(),
            "nir_mean": nir.detach().float().mean(),
            "contrast_mean": normalized_contrast.detach().float().mean(),
            "contrast_std": normalized_contrast.detach().float().std(unbiased=False),
            "padding_fraction": padded.detach().float().mean(),
        }
        return evidence

    def forward(self, normalized_rgbnir: torch.Tensor) -> torch.Tensor:
        evidence = self.explicit_evidence(normalized_rgbnir)
        encoded = self.stem(evidence)
        encoded = self.multi_scale_spectral(encoded)
        return self.final_proj(encoded)


class LanguageConditionedSpectralRouter(nn.Module):
    """Route spectral residuals using both image location and one mask query."""

    def __init__(self, embedding_dim: int = 256, initial_gate_bias: float = -3.0):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.main_norm = nn.GroupNorm(1, embedding_dim)
        self.spectral_norm = nn.GroupNorm(1, embedding_dim)
        self.spatial_gate = nn.Conv2d(embedding_dim * 2, embedding_dim, kernel_size=1)
        self.query_gate = nn.Linear(embedding_dim, embedding_dim)
        self.residual_proj = nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)
        nn.init.zeros_(self.query_gate.weight)
        nn.init.constant_(self.query_gate.bias, float(initial_gate_bias))
        nn.init.zeros_(self.residual_proj.weight)
        nn.init.zeros_(self.residual_proj.bias)
        self.current_gate = torch.tensor(1.0 / (1.0 + math.exp(-initial_gate_bias)))
        self.current_diagnostics: dict[str, torch.Tensor] = {}

    def forward(
        self,
        rgb_embedding: torch.Tensor,
        spectral_embedding: torch.Tensor,
        query_embedding: torch.Tensor,
    ) -> torch.Tensor:
        if rgb_embedding.ndim != 4 or spectral_embedding.shape != rgb_embedding.shape:
            raise ValueError(
                "RGB and spectral embeddings must have equal BCHW shapes; "
                f"got {tuple(rgb_embedding.shape)} and {tuple(spectral_embedding.shape)}"
            )
        if query_embedding.ndim != 2 or query_embedding.shape != (
            rgb_embedding.shape[0],
            self.embedding_dim,
        ):
            raise ValueError(
                "query embedding must be B x embedding_dim; "
                f"got {tuple(query_embedding.shape)}"
            )
        spectral_embedding = spectral_embedding.to(
            device=rgb_embedding.device,
            dtype=rgb_embedding.dtype,
        )
        query_embedding = query_embedding.to(
            device=rgb_embedding.device,
            dtype=rgb_embedding.dtype,
        )
        spatial_logits = self.spatial_gate(
            torch.cat(
                (self.main_norm(rgb_embedding), self.spectral_norm(spectral_embedding)),
                dim=1,
            )
        )
        query_logits = self.query_gate(query_embedding).unsqueeze(-1).unsqueeze(-1)
        gate = torch.sigmoid(spatial_logits + query_logits)
        residual = self.residual_proj(spectral_embedding)
        routed_residual = gate * residual
        output = rgb_embedding + routed_residual

        detached_gate = gate.detach().float()
        probability = detached_gate.clamp(1e-6, 1 - 1e-6)
        entropy = -(
            probability * probability.log()
            + (1 - probability) * (1 - probability).log()
        )
        residual_norm = routed_residual.detach().float().flatten(1).norm(dim=1)
        rgb_norm = rgb_embedding.detach().float().flatten(1).norm(dim=1).clamp_min(1e-12)
        self.current_gate = detached_gate.mean()
        self.current_diagnostics = {
            "gate_mean": detached_gate.mean(),
            "gate_std": detached_gate.std(unbiased=False),
            "gate_entropy": entropy.mean(),
            "gate_active_fraction": (detached_gate > 0.5).float().mean(),
            "routed_residual_to_rgb_norm": (residual_norm / rgb_norm).mean(),
        }
        return output


class LCSERImageEncoder(nn.Module):
    """Frozen RGB SAM encoder plus an explicit trainable evidence encoder."""

    def __init__(self, original_encoder: nn.Module):
        super().__init__()
        self.original_encoder = original_encoder
        self.img_size = original_encoder.img_size
        for parameter in self.original_encoder.parameters():
            parameter.requires_grad = False
        output_dim = int(original_encoder.neck[0].out_channels)
        self.side_network = ExplicitSpectralEvidenceEncoder(output_dim=output_dim)
        self.fusion_modules = nn.ModuleList(
            [LanguageConditionedSpectralRouter(embedding_dim=output_dim)]
        )
        self.current_spectral_evidence: torch.Tensor | None = None

    @property
    def router(self) -> LanguageConditionedSpectralRouter:
        return self.fusion_modules[0]

    def forward(self, normalized_rgbnir: torch.Tensor) -> torch.Tensor:
        if normalized_rgbnir.ndim != 4 or normalized_rgbnir.shape[1] != 4:
            raise ValueError(
                f"LC-SER image encoder expects BCHW RGB-NIR, got {tuple(normalized_rgbnir.shape)}"
            )
        with torch.no_grad():
            rgb_embedding = self.original_encoder(normalized_rgbnir[:, :3])
        spectral_embedding = self.side_network(normalized_rgbnir)
        if spectral_embedding.shape[-2:] != rgb_embedding.shape[-2:]:
            spectral_embedding = F.interpolate(
                spectral_embedding,
                size=rgb_embedding.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        self.current_spectral_evidence = spectral_embedding
        return rgb_embedding


class LCSERLisaModel(SideTunedLisaModel):
    def initialize_lisa_modules(self, config):
        # Reuse the audited SAM loading, decoder/text setup, and freeze policy,
        # then replace only the image-side adapter with LC-SER.
        super().initialize_lisa_modules(config)
        side_tuned_encoder = self.visual_model.image_encoder
        original_encoder = side_tuned_encoder.original_encoder
        self.visual_model.image_encoder = LCSERImageEncoder(original_encoder)
        self.visual_model.image_encoder.side_network.train()
        self.visual_model.image_encoder.fusion_modules.train()
        for parameter in self.visual_model.image_encoder.side_network.parameters():
            parameter.requires_grad = True
        for parameter in self.visual_model.image_encoder.fusion_modules.parameters():
            parameter.requires_grad = True


class LCSERForCausalLM(SideTunedLISAForCausalLM):
    """LISA whose spectral residual is conditioned on each ``[SEG]`` query."""

    lisa_model_class = LCSERLisaModel

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        image_encoder = self.model.visual_model.image_encoder
        dtype = image_encoder.side_network.stem[0].weight.dtype
        pixel_values = pixel_values.to(dtype=dtype)
        image_embeddings = []
        spectral_embeddings = []
        self._last_router_diagnostics = []
        for index in range(pixel_values.shape[0]):
            embedding = image_encoder(pixel_values[index].unsqueeze(0))
            if image_encoder.current_spectral_evidence is None:
                raise RuntimeError("LC-SER evidence encoder did not retain its output")
            image_embeddings.append(embedding)
            spectral_embeddings.append(image_encoder.current_spectral_evidence)
        self._current_spectral_embeddings = torch.cat(spectral_embeddings, dim=0)
        return torch.cat(image_embeddings, dim=0)

    def decode_masks_for_query_embeddings(
        self,
        image_embedding: torch.Tensor,
        query_embeddings: torch.Tensor,
        *,
        input_size: tuple,
        original_size: tuple,
        image_index: int,
    ) -> torch.Tensor:
        if not hasattr(self, "_current_spectral_embeddings"):
            raise RuntimeError("LC-SER spectral evidence is unavailable before mask decoding")
        spectral_embedding = self._current_spectral_embeddings[image_index].unsqueeze(0)
        router = self.model.visual_model.image_encoder.router
        masks = []
        for query in query_embeddings:
            routed_embedding = router(
                image_embedding.unsqueeze(0),
                spectral_embedding,
                query.unsqueeze(0),
            )
            self._last_router_diagnostics.append(
                {
                    key: float(value.detach().cpu())
                    for key, value in router.current_diagnostics.items()
                }
            )
            sparse_embeddings, dense_embeddings = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=query.view(1, 1, -1),
            )
            sparse_embeddings = sparse_embeddings.to(query.dtype)
            low_res_masks, _ = self.model.visual_model.mask_decoder(
                image_embeddings=routed_embedding,
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=input_size,
                original_size=original_size,
            )
            masks.append(pred_mask[:, 0])
        if not masks:
            return image_embedding.new_zeros((0, *original_size))
        return torch.cat(masks, dim=0)

    def router_diagnostics(self) -> list[dict[str, float]]:
        return list(getattr(self, "_last_router_diagnostics", []))


# Model registry and older call sites conventionally import LISAForCausalLM.
LISAForCausalLM = LCSERForCausalLM
