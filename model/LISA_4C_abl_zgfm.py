"""
消融实验模型：+ZGFM（全量旁路主干 + 门控融合，无 Zero-Init）

消融表对应位置：
    Variant  | SSN | SPCA | MSSB | ZGFM | Zero-Init
    +ZGFM    |  √  |  √   |  √   |  √   |    ×

与完整 LISA_4C 的差异：
    1. fusion_modules 使用 GatedFusionModuleNoZeroInit（结构与 GatedFusionModule
       完全相同，但 proj / gate 权重使用 PyTorch 默认 Kaiming uniform 初始化，
       而非 Zero-Init + 强负偏置）
    2. SSN、SPCA、MSSB 均保持激活

其余所有组件均通过继承 model.LISA_4C 复用。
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


class GatedFusionModuleNoZeroInit(nn.Module):
    """
    门控融合模块（结构与 GatedFusionModule 完全相同），但 **不使用 Zero-Init**。

    Zero-Init 的作用：训练初期 gate ≈ 0，光谱特征对主干无扰动，
    随训练推进逐渐打开门。去掉 Zero-Init 后，门控从训练开始即以随机初值介入，
    容易在早期引入较大扰动，稳定性更差——这正是消融 Zero-Init 想验证的假设。

    与 GatedFusionModule 的唯一区别：
        proj.weight / gate.weight  使用 PyTorch 默认 Kaiming uniform 初始化
        proj.bias   / gate.bias    使用 uniform 初始化（不做 -3 偏置）
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        # 默认 PyTorch Kaiming uniform init，不做任何 zero-init / 偏置修改

    def forward(self, side_feat: torch.Tensor, main_feat: torch.Tensor) -> torch.Tensor:
        if side_feat.dtype != main_feat.dtype or side_feat.device != main_feat.device:
            side_feat = side_feat.to(dtype=main_feat.dtype, device=main_feat.device)
        if next(self.parameters()).dtype != main_feat.dtype:
            self.to(dtype=main_feat.dtype, device=main_feat.device)

        side_out = self.proj(self.norm(side_feat))
        gate = torch.sigmoid(
            self.gate(torch.cat([main_feat, side_out], dim=-1))
        )
        self.current_gate = gate.detach().mean()
        return main_feat + gate * side_out


class LisaMetaModelZGFM(_BaseLisaMetaModel):
    """
    在基类完成全量模块初始化后，仅把 fusion_modules 替换为
    GatedFusionModuleNoZeroInit，验证 Zero-Init 对 ZGFM 的必要性。
    """

    def initialize_lisa_modules(self, config):
        super().initialize_lisa_modules(config)

        enc = self.visual_model.image_encoder

        # 把 Zero-Init 版 GatedFusionModule → Kaiming-Init 版
        embed_dim = enc.embed_dim
        n_fusion = len(enc.fusion_modules)
        enc.fusion_modules = nn.ModuleList(
            [GatedFusionModuleNoZeroInit(embed_dim) for _ in range(n_fusion)]
        )

        # 确保所有旁路参数可训练
        for param in enc.side_network.parameters():
            param.requires_grad = True
        for param in enc.fusion_modules.parameters():
            param.requires_grad = True

        print("[Ablation-ZGFM] fusion_modules→GatedFusionModuleNoZeroInit(Kaiming). "
              "SPCA + MSSB + 门控结构均保持激活，仅去除 Zero-Init。")


class LisaModelZGFM(LisaMetaModelZGFM, LlavaLlamaModel):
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


class LISAForCausalLMZGFM(_BaseLISAForCausalLM):
    """
    与 LISAForCausalLM 完全一致，仅把 self.model 替换为 LisaModelZGFM。
    forward / model_forward / get_visual_embs / evaluate 全部通过继承复用。
    """

    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(
            f"[Ablation-ZGFM] Initializing LISA with SSN+SPCA+MSSB+ZGFM(NoZeroInit) adapter: "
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

        LlavaLlamaForCausalLM.__init__(self, config)

        self.model = LisaModelZGFM(
            config, sam_in_channels=self.sam_in_channels, **kwargs
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
