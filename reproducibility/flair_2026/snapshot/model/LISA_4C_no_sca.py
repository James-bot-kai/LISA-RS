"""
消融实验模型：LISA_4C 去掉 SpectralChannelAttention (SPCA / 光谱感知通道注意力)。

与原始 LISA_4C 的唯一区别：
    SpectralSideNetwork 中的 self.spectral_attn 被替换为 nn.Identity，
    即旁路不再做波段重标定，stem 第一层直接看到原始多光谱输入。

其他所有组件（SAM、LLaVA、GatedFusion、MSSB、Mask Decoder、Loss 计算、
evaluate 可视化钩子等）均继承自 model.LISA_4C，保持完全一致，
以确保消融结果只反映 SpectralChannelAttention 模块的贡献。
"""

import torch.nn as nn

from .LISA_4C import (
    LisaMetaModel as _BaseLisaMetaModel,
    LISAForCausalLM as _BaseLISAForCausalLM,
)
from .llava.model.language_model.llava_llama import (
    LlavaLlamaModel,
    LlavaLlamaForCausalLM,
)


class LisaMetaModelNoSCA(_BaseLisaMetaModel):
    """在基类完成模块初始化后，用 Identity 替换掉 SpectralChannelAttention。"""

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)

        # 消融：去掉光谱感知通道注意力
        self.visual_model.image_encoder.side_network.spectral_attn = nn.Identity()

        # 替换后重新确保旁路参数可训练
        for param in self.visual_model.image_encoder.side_network.parameters():
            param.requires_grad = True

        print("[Ablation-NoSCA] SpectralChannelAttention replaced with nn.Identity.")


class LisaModelNoSCA(LisaMetaModelNoSCA, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(LisaModelNoSCA, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class LISAForCausalLMNoSCA(_BaseLISAForCausalLM):
    """
    与 LISAForCausalLM 完全一致，仅把 self.model 替换为 LisaModelNoSCA。
    forward / model_forward / get_visual_embs / evaluate 全部通过继承复用。
    """

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(
            f"[Ablation-NoSCA] Initializing LISA with Multi-Channel Input Adapter: "
            f"{self.sam_in_channels} -> 3 channels"
        )

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14-336"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")

        # 跳过 _BaseLISAForCausalLM 的 __init__（它会实例化原版 LisaModel），
        # 直接调用 LlavaLlamaForCausalLM 初始化底座。
        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelNoSCA(
            config, sam_in_channels=self.sam_in_channels, **kwargs
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
