"""
消融实验模型：+SPCA（旁路主干 + 光谱感知通道注意力，无 MSSB、无 ZGFM、无 Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +SPCA    |  √  |  √   |  ×   |  ×   |    ×

与完整 LISA_4C 的差异：
    1. multi_scale_spectral → nn.Identity（去掉 MSSB）
    2. fusion_modules       → SimpleFusionModule（去掉 ZGFM 门控与 Zero-Init）
    3. spectral_attn 保持 SpectralChannelAttention（SPCA 激活）

其余所有组件均通过继承 model.LISA_4C 复用。
"""

import torch
import torch.nn as nn

from .LISA_4C import (
    LisaMetaModel as _BaseLisaMetaModel,
    LISAForCausalLM as _BaseLISAForCausalLM,
)
from .LISA_4C_abl_ssn import SimpleFusionModule
from .llava.model.language_model.llava_llama import (
    LlavaLlamaModel,
    LlavaLlamaForCausalLM,
)


class LisaMetaModelSPCA(_BaseLisaMetaModel):
    """
    在基类完成全量模块初始化后，去除 MSSB、ZGFM、Zero-Init，
    保留 SPCA + 旁路 CNN stem + 简单残差融合。
    """

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)

        enc = self.visual_model.image_encoder

        # 1. 去掉 MSSB（多尺度光谱块）→ Identity
        #    MSSB 输入输出均为 [B, 256, H/16, W/16]，Identity 可直接替换
        enc.side_network.multi_scale_spectral = nn.Identity()

        # 2. 去掉 ZGFM + Zero-Init → SimpleFusionModule（Kaiming init）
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

        print("[Ablation-SPCA] multi_scale_spectral→Identity, "
              "fusion_modules→SimpleFusionModule(Kaiming). SPCA 保持激活。")


class LisaModelSPCA(LisaMetaModelSPCA, LlavaLlamaModel):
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


class LISAForCausalLMSPCA(_BaseLISAForCausalLM):
    """
    与 LISAForCausalLM 完全一致，仅把 self.model 替换为 LisaModelSPCA。
    forward / model_forward / get_visual_embs / evaluate 全部通过继承复用。
    """

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(
            f"[Ablation-SPCA] Initializing LISA with SSN+SPCA adapter: "
            f"{self.sam_in_channels} channels"
        )

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14-336"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")

        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelSPCA(
            config, sam_in_channels=self.sam_in_channels, **kwargs
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
