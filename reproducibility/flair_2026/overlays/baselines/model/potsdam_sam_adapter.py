"""Official ICCVW 2023 SAM-Adapter prompt generation inside the common LISA.

Upstream commit 041277f864ab0af43a580053089bda09ade6bbb6 is vendored
unchanged in sam_adapter_official. RGB-NIR extension: four-band input and
hint patch embeddings; the input embedding is trainable as in the SAM-LoRA
control. Shared language and mask modules are unchanged.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import potsdam_capacity_controls as controls
from .sam_adapter_official.image_encoder import PromptGenerator

UPSTREAM_COMMIT = '041277f864ab0af43a580053089bda09ade6bbb6'


class SamAdapterEncoder(controls.Direct4Encoder):
    def __init__(self, encoder):
        super().__init__(encoder)
        width = encoder.patch_embed.proj.out_channels
        patch_size = encoder.patch_embed.proj.kernel_size[0]
        # Preserve all downstream common-module initialization substreams.
        with torch.random.fork_rng(devices=[]):
            self.prompt_generator = PromptGenerator(
                scale_factor=32, prompt_type='highpass', embed_dim=width,
                tuning_stage=1234, depth=len(encoder.blocks), input_type='fft',
                freq_nums=0.25, handcrafted_tune=True, embedding_tune=True,
                adaptor='adaptor', img_size=encoder.img_size, patch_size=patch_size)
            old = self.prompt_generator.prompt_generator.proj
            hint = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride,
                             old.padding, bias=old.bias is not None).to(old.weight)
            with torch.no_grad():
                hint.weight[:, :3].copy_(old.weight)
                hint.weight[:, 3:4].copy_(old.weight.mean(1, keepdim=True))
                if old.bias is not None:
                    hint.bias.copy_(old.bias)
            self.prompt_generator.prompt_generator.proj = hint
        self.prompt_generator.to(encoder.patch_embed.proj.weight)
        self.enable_training()

    def enable_training(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.original_encoder.patch_embed.parameters():
            parameter.requires_grad = True
        prompt_generator = getattr(self, 'prompt_generator', None)
        if prompt_generator is not None:
            for parameter in prompt_generator.parameters():
                parameter.requires_grad = True

    def forward(self, x):
        encoder = self.original_encoder
        generator = self.prompt_generator
        x = x[:, :4]
        main = encoder.patch_embed(x)
        embedding = generator.init_embeddings(main)
        # cuFFT has no BF16 implementation in the audited torch/CUDA runtime.
        # Keep upstream FFT arithmetic in FP32 and cast before the learned conv.
        filtered = generator.fft(x.float(), generator.freq_nums)
        handcrafted = generator.prompt_generator(filtered.to(main.dtype))
        prompts = generator.get_prompt(handcrafted, embedding)
        if encoder.pos_embed is not None:
            main = main + encoder.pos_embed
        batch, height, width = main.shape[:3]
        for index, block in enumerate(encoder.blocks):
            main = prompts[index].reshape(batch, height, width, -1) + main
            main = checkpoint(block, main, use_reentrant=False) if self.training else block(main)
        return encoder.neck(main.permute(0, 3, 1, 2))


def install_controls():
    if getattr(controls, '_sam_adapter_installed', False):
        return
    original = controls.configure_encoder
    def configure(encoder, variant):
        if variant == 'sam-adapter':
            return SamAdapterEncoder(encoder.original_encoder)
        return original(encoder, variant)
    controls.configure_encoder = configure
    controls.VARIANTS += ('sam-adapter',)
    controls._sam_adapter_installed = True
