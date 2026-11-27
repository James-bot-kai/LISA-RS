"""
消融实验模型：LISA_4C 仅在后半段（块索引 19,23,27,31）融合（共 4 个融合点）。

设计：ViT-H 共 32 个块，后 16 个块（后期层）负责语义概念和对象级抽象。
本实验将 4 个 ZGFM 集中在后期层，验证"后期光谱注入"的有效性。

融合点（0-indexed）：19, 23, 27, 31（对应 k=4 全局策略的后半段）

消融目的：验证光谱信息是否在高级语义推理阶段更有价值。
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

# 后 16 个块中 k=4 间隔的融合点（块索引 16-31）
_LATE_FUSION_INDICES = [19, 23, 27, 31]


class LisaMetaModelFusionLate(_BaseLisaMetaModel):
    def _get_fusion_kwargs(self):
        return {"fusion_indices": _LATE_FUSION_INDICES}

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)
        print(f"[Ablation-FusionLate] fusion only at late blocks {_LATE_FUSION_INDICES}.")


class LisaModelFusionLate(LisaMetaModelFusionLate, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(LisaModelFusionLate, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class LISAForCausalLMFusionLate(_BaseLISAForCausalLM):
    """仅后期融合变体，forward / evaluate 全部继承基类。"""

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(f"[Ablation-FusionLate] Initializing LISA: {self.sam_in_channels} channels, "
              f"fusion_indices={_LATE_FUSION_INDICES}")

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower", "openai/clip-vit-large-patch14-336")
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")

        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelFusionLate(config, sam_in_channels=self.sam_in_channels, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
