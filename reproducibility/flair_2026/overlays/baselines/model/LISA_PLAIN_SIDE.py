"""Plain side encoder with the original stable, gated fusion unchanged.

This is an architecture comparator, NOT a single-factor ablation of all modules.
Replace input attention by Identity and MSSB by one conventional 3x3 convolution.
Keep the stem, output projection, fusion positions, gates and initialization.
"""
import torch
from torch import nn

from .LISA_4C import LISAForCausalLM as BaseLISA, LisaModel as BaseLisaModel
from .llava.model.language_model.llava_llama import LlavaLlamaForCausalLM


def simplify_side_encoder(encoder):
    side = encoder.side_network
    if getattr(side, "plain_side_applied", False):
        raise ValueError("plain-side intervention was already applied")
    reference = side.final_proj.weight
    devices = [reference.device.index] if reference.is_cuda else []
    # Do not change subsequent initialization of shared language/SAM modules.
    with torch.random.fork_rng(devices=devices):
        block = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.GELU(), nn.Dropout(0.1),
        )
        nn.init.kaiming_normal_(block[0].weight, mode="fan_out", nonlinearity="relu")
    if reference.is_meta:
        # HF low_cpu_mem_usage constructs parameters on meta but normally
        # leaves buffers materialized. Moving the whole block to meta would
        # discard BatchNorm's running statistics and scalar batch counter;
        # transformers 4.31 cannot materialize that missing scalar buffer.
        # Keep the same parameter layout and preserve real buffer defaults.
        block.to(dtype=reference.dtype)
    else:
        block.to(device=reference.device, dtype=reference.dtype)
    block.train(side.training)
    side.spectral_attn = nn.Identity()
    side.multi_scale_spectral = block
    side.plain_side_applied = True
    return encoder


class PlainSideLisaModel(BaseLisaModel):
    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)
        simplify_side_encoder(self.visual_model.image_encoder)


class PlainSideForCausalLM(BaseLISA):
    # Explicit constructor also supports the frozen Sep-14 parent, which lacks
    # the newer lisa_model_class injection hook. All forward/loss logic is reused.
    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        if self.sam_in_channels != 4:
            raise ValueError("plain-side comparator requires RGB-NIR four-channel input")
        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower", "openai/clip-vit-large-patch14-336")
        else:
            config.mm_vision_tower = config.vision_tower
        self.seg_token_idx = kwargs.pop("seg_token_idx")
        LlavaLlamaForCausalLM.__init__(self, config)
        self.model = PlainSideLisaModel(config, sam_in_channels=4, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


LISAForCausalLM = PlainSideForCausalLM
