"""Q/V LoRA on all SAM ViT-H blocks, with the shared trainable four-band input.

This is an image-side LoRA baseline inside LISA, not the spectral side network.
LoRA follows W + (alpha/r) B A, Kaiming A / zero B initialization; reference:
https://github.com/microsoft/LoRA . All original SAM blocks remain frozen.
"""
import math

import torch
from torch import nn

from . import potsdam_capacity_controls as controls


class QVLoRA(nn.Module):
    def __init__(self, base, rank, alpha=None, dropout=0.05):
        super().__init__()
        self.base = base
        self.width = base.in_features
        if base.out_features != 3 * self.width:
            raise ValueError("Expected the original fused QKV projection")
        self.rank = int(rank)
        self.alpha = float(2 * rank if alpha is None else alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout)
        self.sam_lora_a_q = nn.Linear(self.width, rank, bias=False)
        self.sam_lora_b_q = nn.Linear(rank, self.width, bias=False)
        self.sam_lora_a_v = nn.Linear(self.width, rank, bias=False)
        self.sam_lora_b_v = nn.Linear(rank, self.width, bias=False)
        for a,b in [(self.sam_lora_a_q,self.sam_lora_b_q),(self.sam_lora_a_v,self.sam_lora_b_v)]:
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        original = self.base(x)
        dropped = self.dropout(x)
        dq = self.sam_lora_b_q(self.sam_lora_a_q(dropped)) * self.scaling
        dv = self.sam_lora_b_v(self.sam_lora_a_v(dropped)) * self.scaling
        width = self.width
        return torch.cat([original[..., :width] + dq,
                          original[..., width:2*width],
                          original[..., 2*width:] + dv], dim=-1)


class SamLoRAEncoder(controls.Direct4Encoder):
    def __init__(self, encoder, rank):
        self.sam_lora_rank = int(rank)
        super().__init__(encoder)
        # Preserve the RNG stream used subsequently by shared LISA modules.
        with torch.random.fork_rng(devices=[]):
            for block in self.original_encoder.blocks:
                block.attn.qkv = QVLoRA(block.attn.qkv, rank)
        self.enable_training()

    def enable_training(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.original_encoder.patch_embed.parameters():
            parameter.requires_grad = True
        for name,parameter in self.original_encoder.named_parameters():
            if ".sam_lora_" in name:
                parameter.requires_grad = True


def install_controls():
    if getattr(controls, "_sam_lora_installed", False):
        return
    original = controls.configure_encoder
    def configure(encoder, variant):
        if variant.startswith("sam-lora-r"):
            rank = int(variant.rsplit("r",1)[1])
            if rank not in (16,64):
                raise ValueError(rank)
            return SamLoRAEncoder(encoder.original_encoder, rank)
        return original(encoder, variant)
    controls.configure_encoder = configure
    controls.VARIANTS = controls.VARIANTS + ("sam-lora-r16", "sam-lora-r64")
    controls._sam_lora_installed = True
