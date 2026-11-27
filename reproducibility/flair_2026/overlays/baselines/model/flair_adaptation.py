"""Keep original FLAIR shared initialization; replace only image adaptation later."""
import torch
from .LISA_4C import LISAForCausalLM


class AdaptationLISA(LISAForCausalLM):
    # Inherit the original constructor exactly, including shared-module RNG use.
    # The image encoder is replaced after language/token/mask initialization.
    def get_visual_embs(self, pixel_values):
        encoder = self.model.visual_model.image_encoder
        dtype = next(encoder.parameters()).dtype
        return torch.cat([encoder(image.unsqueeze(0).to(dtype=dtype)) for image in pixel_values], 0)
