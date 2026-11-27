"""
消融实验模型：LISA_4C 融合频率 k=8（共 4 个融合点）。

与原始 LISA_4C（k=4，8 个融合点）的唯一区别：
    SideTunedImageEncoder 每 8 个 Transformer block 插入一次 ZGFM，
    融合点为块索引 7,15,23,31（共 4 次），频率是基准的 1/2。

消融目的：验证更低融合频率是否在减少参数的同时仍能保持性能。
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


class LisaMetaModelFusionK8(_BaseLisaMetaModel):
    def _get_fusion_kwargs(self):
        return {"fusion_freq": 8}

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)
        print("[Ablation-FusionK8] fusion_freq=8 (4 fusion points: 7,15,23,31).")


class LisaModelFusionK8(LisaMetaModelFusionK8, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(LisaModelFusionK8, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class LISAForCausalLMFusionK8(_BaseLISAForCausalLM):
    """k=8 融合频率变体，forward / evaluate 全部继承基类。"""

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(f"[Ablation-FusionK8] Initializing LISA: {self.sam_in_channels} channels, fusion_freq=8")

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower", "openai/clip-vit-large-patch14-336")
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")

        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelFusionK8(config, sam_in_channels=self.sam_in_channels, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
