"""Fixed-capacity Potsdam controls. Positions are zero-based, after each block."""
import os
from collections import defaultdict

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .LISA_4C import LISAForCausalLM as BaseLISA, LisaModel as BaseLisaModel, SideTunedImageEncoder
from .LISA_PLAIN_SIDE import simplify_side_encoder
from .llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

SCHEDULES = {
    "uniform8": [3, 7, 11, 15, 19, 23, 27, 31],
    "plain8": [3, 7, 11, 15, 19, 23, 27, 31],
    "early8": [1, 3, 5, 7, 9, 11, 13, 15],
    "late8": [17, 19, 21, 23, 25, 27, 29, 31],
    "endstack8": [31] * 8,
}
VARIANTS = tuple(SCHEDULES) + ("direct4-b2",)


class ScheduledSideEncoder(SideTunedImageEncoder):
    def forward(self, x):
        main = self.original_encoder.patch_embed(x[:, :3])
        if self.original_encoder.pos_embed is not None:
            main = main + self.original_encoder.pos_embed
        if self.training and not main.requires_grad:
            main.requires_grad_(True)
        side = self.side_network(x[:, :4]).permute(0, 2, 3, 1).to(main)
        for index, block in enumerate(self.original_encoder.blocks):
            main = checkpoint(block, main, use_reentrant=False) if self.training else block(main)
            for fusion_index in self.capacity_schedule.get(index, ()):
                main = self.fusion_modules[fusion_index](side_feat=side, main_feat=main)
        return self.original_encoder.neck(main.permute(0, 3, 1, 2))


class Direct4Encoder(nn.Module):
    """Trainable 4-band patch embedding and the first two original SAM blocks."""
    def __init__(self, encoder):
        super().__init__()
        self.original_encoder = encoder
        self.img_size = encoder.img_size
        old = encoder.patch_embed.proj
        with torch.random.fork_rng(devices=[]):
            new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride,
                            old.padding, bias=old.bias is not None).to(old.weight)
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight)
            new.weight[:, 3:4].copy_(old.weight.mean(1, keepdim=True))
            if old.bias is not None:
                new.bias.copy_(old.bias)
        encoder.patch_embed.proj = new
        self.enable_training()

    def enable_training(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
        for module in (self.original_encoder.patch_embed, *self.original_encoder.blocks[:2]):
            for parameter in module.parameters():
                parameter.requires_grad = True

    def forward(self, x):
        encoder = self.original_encoder
        main = encoder.patch_embed(x[:, :4])
        if encoder.pos_embed is not None:
            main = main + encoder.pos_embed
        for block in encoder.blocks:
            main = checkpoint(block, main, use_reentrant=False) if self.training else block(main)
        return encoder.neck(main.permute(0, 3, 1, 2))


def configure_encoder(encoder, variant):
    if variant == "direct4-b2":
        return Direct4Encoder(encoder.original_encoder)
    if variant not in SCHEDULES:
        raise ValueError(variant)
    if len(encoder.fusion_modules) != 8:
        raise ValueError("All location controls require exactly eight fusion modules")
    encoder.__class__ = ScheduledSideEncoder
    schedule = defaultdict(list)
    for module_index, block_index in enumerate(SCHEDULES[variant]):
        schedule[block_index].append(module_index)
    encoder.capacity_schedule = dict(schedule)
    encoder._fusion_indices = list(SCHEDULES[variant])
    if variant == "plain8":
        simplify_side_encoder(encoder)
    return encoder


class CapacityLisaModel(BaseLisaModel):
    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)
        # Configure only after shared mask/text modules have been initialized.
        self.visual_model.image_encoder = configure_encoder(
            self.visual_model.image_encoder, config.potsdam_capacity_variant)


class CapacityLISA(BaseLISA):
    def __init__(self, config, **kwargs):
        config.potsdam_capacity_variant = os.environ["POTSDAM_CAPACITY_VARIANT"]
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        if self.sam_in_channels != 4:
            raise ValueError("This experiment requires RGB-NIR on every arm")
        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower")
        else:
            config.mm_vision_tower = config.vision_tower
        self.seg_token_idx = kwargs.pop("seg_token_idx")
        LlavaLlamaForCausalLM.__init__(self, config)
        self.model = CapacityLisaModel(config, sam_in_channels=4, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_visual_embs(self, pixel_values):
        encoder = self.model.visual_model.image_encoder
        dtype = next(encoder.parameters()).dtype
        return torch.cat([encoder(image.unsqueeze(0).to(dtype=dtype)) for image in pixel_values], 0)
