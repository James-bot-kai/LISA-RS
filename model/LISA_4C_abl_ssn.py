"""
消融实验模型：+SSN only（仅旁路主干，无 SPCA、无 MSSB、无 ZGFM、无 Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +SSN     |  √  |  ×   |  ×   |  ×   |    ×

与完整 LISA_4C 的差异：
    1. spectral_attn      → nn.Identity（去掉 SPCA）
    2. multi_scale_spectral → nn.Identity（去掉 MSSB）
    3. fusion_modules     → SimpleFusionModule（去掉 ZGFM 门控与 Zero-Init，
                            改为带 Kaiming 初始化的直接残差投影）

其余所有组件（SAM 主干、LLaVA、Mask Decoder、Loss、evaluate 钩子）均通过
继承 model.LISA_4C 复用，确保消融结论只反映各组件本身的贡献。
"""

import torch
import torch.nn as nn

from .LISA_4C import (
    LisaMetaModel as _BaseLisaMetaModel,
    LISAForCausalLM as _BaseLISAForCausalLM,
)
from .llava.model.language_model.llava_llama import (
    LlavaLlamaModel,
    LlavaLlamaForCausalLM,
)


class SimpleFusionModule(nn.Module):
    """
    无门控、无 Zero-Init 的简单残差融合模块。

    用于消融 ZGFM（门控融合）和 Zero-Init 对性能的贡献。
    旁路特征经 LayerNorm + Linear（Kaiming 默认初始化）后直接与主干相加。
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        # 默认 PyTorch Kaiming uniform 初始化（不做 zero-init）

    def forward(self, side_feat: torch.Tensor, main_feat: torch.Tensor) -> torch.Tensor:
        if side_feat.dtype != main_feat.dtype or side_feat.device != main_feat.device:
            side_feat = side_feat.to(dtype=main_feat.dtype, device=main_feat.device)
        if next(self.parameters()).dtype != main_feat.dtype:
            self.to(dtype=main_feat.dtype, device=main_feat.device)
        return main_feat + self.proj(self.norm(side_feat))


class LisaMetaModelSSNOnly(_BaseLisaMetaModel):
    """
    在基类完成全量模块初始化后，逐步去除 SPCA、MSSB、ZGFM、Zero-Init，
    只保留最基础的旁路 CNN stem + 简单残差融合。
    """

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)

        enc = self.visual_model.image_encoder

        # 1. 去掉 SPCA（光谱感知通道注意力）→ Identity
        enc.side_network.spectral_attn = nn.Identity()

        # 2. 去掉 MSSB（多尺度光谱块）→ Identity
        #    MSSB 输入输出均为 [B, 256, H/16, W/16]，Identity 可直接替换
        enc.side_network.multi_scale_spectral = nn.Identity()

        # 3. 去掉 ZGFM + Zero-Init → SimpleFusionModule（Kaiming init）
        embed_dim = enc.embed_dim
        n_fusion = len(enc.fusion_modules)
        enc.fusion_modules = nn.ModuleList(
            [SimpleFusionModule(embed_dim) for _ in range(n_fusion)]
        )

        # 确保所有旁路参数可训练
        for param in enc.side_network.parameters():
            param.requires_grad = True
        for param in enc.fusion_modules.parameters():
            param.requires_grad = True

        print("[Ablation-SSNOnly] spectral_attn→Identity, multi_scale_spectral→Identity, "
              "fusion_modules→SimpleFusionModule(Kaiming).")


class LisaModelSSNOnly(LisaMetaModelSSNOnly, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class LISAForCausalLMSSNOnly(_BaseLISAForCausalLM):
    """
    与 LISAForCausalLM 完全一致，仅把 self.model 替换为 LisaModelSSNOnly。
    forward / model_forward / get_visual_embs / evaluate 全部通过继承复用。
    """

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(
            f"[Ablation-SSNOnly] Initializing LISA with side-network-only adapter: "
            f"{self.sam_in_channels} channels"
        )

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")

        # 跳过 _BaseLISAForCausalLM.__init__（会实例化原版 LisaModel），
        # 直接调用底座 LlavaLlamaForCausalLM。
        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelSSNOnly(
            config, sam_in_channels=self.sam_in_channels, **kwargs
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
