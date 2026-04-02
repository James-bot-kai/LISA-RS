from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.checkpoint import checkpoint

from transformers import BitsAndBytesConfig, CLIPVisionModel

from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_PATCH_TOKEN)
from .SpectralChannelAttention import SpectralChannelAttention

from .llava.model.language_model.llava_llama import (LlavaLlamaForCausalLM,
                                                     LlavaLlamaModel)
from .segment_anything import build_sam_vit_h
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.checkpoint import checkpoint

from transformers import BitsAndBytesConfig, CLIPVisionModel

from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_PATCH_TOKEN)
from .SpectralChannelAttention import SpectralChannelAttention

from .llava.model.language_model.llava_llama import (LlavaLlamaForCausalLM,
                                                     LlavaLlamaModel)
from .segment_anything import build_sam_vit_h


def plot_feature_map(feature_tensor, original_rgb, save_path, title="Feature Map"):
    # 针对 CNN 旁路输出 [C, H, W]
    if len(feature_tensor.shape) == 3 and feature_tensor.shape[0] < feature_tensor.shape[1]:
        heatmap = torch.mean(feature_tensor, dim=0).numpy()
    # 针对 ViT 主干输出 [H, W, C]
    elif len(feature_tensor.shape) == 3 and feature_tensor.shape[-1] > feature_tensor.shape[0]:
        heatmap = torch.mean(feature_tensor, dim=-1).numpy()
    else:
        heatmap = feature_tensor.numpy()

    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)
    heatmap = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    # 1. 确保它是 NumPy 数组，并且压平多通道 (把 256 个通道求平均，变成单通道)
    if len(heatmap_resized.shape) == 3:
        # 判断通道数 C 在前 (C, H, W) 还是在后 (H, W, C)
        if heatmap_resized.shape[0] < heatmap_resized.shape[1] and heatmap_resized.shape[0] < heatmap_resized.shape[2]:
            heatmap_2d = np.mean(heatmap_resized, axis=0)  # 对第一维(通道)求平均
        else:
            heatmap_2d = np.mean(heatmap_resized, axis=-1)  # 对最后一维(通道)求平均
    else:
        heatmap_2d = heatmap_resized

    # 强行脱掉多余的外壳，确保变成纯粹的二维 (H, W)
    heatmap_2d = np.squeeze(heatmap_2d)

    # 2. 归一化到 0.0 ~ 1.0 之间 (加 1e-8 防止除以 0)
    heatmap_norm = (heatmap_2d - np.min(heatmap_2d)) / (np.max(heatmap_2d) - np.min(heatmap_2d) + 1e-8)

    # 3. 映射到 0~255，并转换成 cv2 认识的 uint8 (现在的格式绝对是 CV_8UC1 单通道了！)
    heatmap_uint8 = np.uint8(255 * heatmap_norm)

    # 4. 终于可以安全上色了！
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    superimposed_img = heatmap_color * 0.4 + original_rgb * 0.6
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Input RGB")
    axes[0].axis('off')
    # 1. 确保把它从 GPU 转回 CPU 并且变成 numpy 数组
    if hasattr(heatmap, 'detach'):
        heatmap = heatmap.detach().cpu().float().numpy()

    # 2. 如果是 (256, 64, 64) 这样的三维多通道数据，把它拍扁求平均
    if len(heatmap.shape) == 3:
        # 沿着第 0 维度（也就是那个 256 通道）求平均值
        heatmap = np.mean(heatmap, axis=0)

    # 3. 这时候 heatmap 变成了干净的 (64, 64)，可以安全画图了！
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title(title)
    axes[1].axis('off')
    axes[2].imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Superimposed")
    axes[2].axis('off')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)  # dpi=150兼顾清晰和速度
    plt.close(fig)


# =================================================================
# Scheme 3: Side-Tuning Modules
# =================================================================

class ASPP(nn.Module):
    """
    空洞空间卷积池化金字塔 (Atrous Spatial Pyramid Pooling)
    用于提取多尺度上下文特征。
    """

    def __init__(self, in_channels, out_channels, dilations=[3, 6]):
        super(ASPP, self).__init__()
        # 1. 1x1 Conv (保留原始感受野)
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 2. 3x3 Conv, dilation=dilations[0] (中等感受野)
        self.aspp2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilations[0], dilation=dilations[0], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 3. 3x3 Conv, dilation=dilations[1] (大感受野)
        self.aspp3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 4. 全局平均池化 (获取全局图像级上下文)
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GELU()
        )
        # 5. 融合投影层
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout(0.1)  # 稍微加点 Dropout 防止过拟合
        )

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.global_avg_pool(x)
        # 将全局池化特征上采样回原来的空间尺寸
        x4 = x4.expand(-1, -1, x.shape[2], x.shape[3])

        # 在通道维度拼接
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)
        return self.project(x_concat)


class SpectralSideNetwork(nn.Module):
    """
    结合 CNN 逐步下采样与 ASPP 多尺度特征提取
    """

    def __init__(self, in_chans=1, embed_dim=1280):
        super().__init__()

        # 遥感专属：光谱感知通道注意力，放在最前面
        self.spectral_attn = SpectralChannelAttention(in_chans=in_chans)

        # 前期特征提取：逐步下采样到 1/16，通道数扩展到 256
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # 核心模块：ASPP 提取多尺度光谱上下文
        self.aspp = ASPP(in_channels=256, out_channels=256, dilations=[3, 6])

        # 最终映射：将通道数对齐到 ViT 的 embed_dim (1280)
        self.final_proj = nn.Conv2d(256, embed_dim, kernel_size=1)

        # Kaiming 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.spectral_attn(x)  # 波段重标定  [B, C_in, H, W]
        x = self.stem(x)  # 输出: [B, 256, H/16, W/16]
        x = self.aspp(x)  # 输出: [B, 256, H/16, W/16]
        x = self.final_proj(x)  # 输出: [B, 1280, H/16, W/16]
        return x


# class GatedFusionModule(nn.Module):
#     """
#     基于 Zero-Convolution 思想的纯净零初始化融合模块。
#     初始时不影响 SAM 主干，随着训练逐渐注入光谱特征。
#     """
#
#     def __init__(self, embed_dim):
#         super().__init__()
#         self.norm = nn.LayerNorm(embed_dim)
#         self.proj = nn.Linear(embed_dim, embed_dim)
#
#         # 👑 最核心的零初始化：强行置零权重和偏置
#         nn.init.zeros_(self.proj.weight)
#         nn.init.zeros_(self.proj.bias)
#
#     def forward(self, side_feat, main_feat):
#         target_dtype = main_feat.dtype
#         target_device = main_feat.device
#
#         # 对齐数据类型和设备
#         if side_feat.dtype != target_dtype or side_feat.device != target_device:
#             side_feat = side_feat.to(dtype=target_dtype, device=target_device)
#
#         if self.proj.weight.dtype != target_dtype:
#             self.to(dtype=target_dtype, device=target_device)
#
#         # 获取旁路投影特征
#         side_out = self.proj(self.norm(side_feat))
#
#         # 纯净相加，完美融合
#         return main_feat + side_out

class GatedFusionModule(nn.Module):
    """
    基于 Zero-Convolution 思想的门控融合模块。

    设计要点：
    1. Zero-Init：训练初期 gate ≈ 0，光谱特征完全不扰动 SAM 主干，
       随训练推进门逐渐打开，实现"渐进式"光谱注入。
    2. 真正的门控：用 sigmoid gate 代替直接残差相加，
       让模型自适应地决定每个位置注入多少光谱信息。
    3. 数据类型自动对齐：兼容 fp16/bf16 混合精度训练。
    """

    def __init__(self, embed_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Linear(embed_dim * 2, embed_dim)

        # proj 零初始化：训练开始时旁路输出为零向量
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # gate 零初始化权重 + 强负偏置
        # sigmoid(-3) ≈ 0.047，确保训练初期门几乎完全关闭
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, side_feat, main_feat):
        # 对齐数据类型和设备（兼容混合精度）
        if side_feat.dtype != main_feat.dtype or side_feat.device != main_feat.device:
            side_feat = side_feat.to(dtype=main_feat.dtype, device=main_feat.device)
        if next(self.parameters()).dtype != main_feat.dtype:
            self = self.to(dtype=main_feat.dtype, device=main_feat.device)

        # 旁路特征投影
        side_out = self.proj(self.norm(side_feat))          # [B, H, W, C]

        # 门控权重：由主干特征和旁路特征共同决定
        gate = torch.sigmoid(
            self.gate(torch.cat([main_feat, side_out], dim=-1))
        )                                                    # [B, H, W, C]，值域 (0, 1)

        # 记录当前批次的门控权重，供可视化工具调用
        self.current_gate = gate.detach().mean()
        # 门控残差融合
        return main_feat + gate * side_out


class SideTunedImageEncoder(nn.Module):
    def __init__(self, original_encoder, side_in_chans=1, fusion_freq=4):
        super().__init__()
        self.original_encoder = original_encoder
        self.img_size = original_encoder.img_size

        self.embed_dim = original_encoder.patch_embed.proj.out_channels
        self.fusion_freq = fusion_freq

        self.side_network = SpectralSideNetwork(in_chans=side_in_chans, embed_dim=self.embed_dim)

        num_blocks = len(original_encoder.blocks)
        num_fusions = (num_blocks + fusion_freq - 1) // fusion_freq
        self.fusion_modules = nn.ModuleList([
            GatedFusionModule(self.embed_dim) for _ in range(num_fusions)
        ])

        # 冻结原始参数
        for param in self.original_encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        rgb = x[:, :3, :, :]
        # 直接传入整个多通道数据，side_network 内部会先做通道注意力重标定，再提取特征
        spectral = x

        x_rgb = self.original_encoder.patch_embed(rgb)
        if self.original_encoder.pos_embed is not None:
            x_rgb = x_rgb + self.original_encoder.pos_embed

        # ==========================================================
        # 👑 关键补丁：
        # 因为原始主干（patch_embed）被冻结，此时 x_rgb 的 requires_grad 为 False。
        # PyTorch 的 checkpoint 要求输入张量必须能计算梯度，否则会直接报错退出。
        # 这里手动开启梯度追踪，不会影响冻结的主干，但能确保梯度顺利流向你的旁路！
        # ==========================================================
        if self.training and not x_rgb.requires_grad:
            x_rgb.requires_grad_(True)

        x_spectral = self.side_network(spectral)
        x_spectral = x_spectral.permute(0, 2, 3, 1)  # [B, 64, 64, 1280]

        target_dtype = x_rgb.dtype
        target_device = x_rgb.device
        if x_spectral.dtype != target_dtype or x_spectral.device != target_device:
            x_spectral = x_spectral.to(dtype=target_dtype, device=target_device)

        fusion_idx = 0
        for i, blk in enumerate(self.original_encoder.blocks):
            # ==========================================================
            # 🛠 修改点：使用 checkpoint 用时间换显存
            # use_reentrant=False 是 PyTorch 2.0+ 推荐的安全写法
            # ==========================================================
            x_rgb = checkpoint(blk, x_rgb, use_reentrant=False)

            if (i + 1) % self.fusion_freq == 0:
                if fusion_idx < len(self.fusion_modules):
                    x_rgb = self.fusion_modules[fusion_idx](side_feat=x_spectral, main_feat=x_rgb)
                    fusion_idx += 1

        x_rgb = self.original_encoder.neck(x_rgb.permute(0, 3, 1, 2))
        return x_rgb


# =================================================================
# Loss Functions
# =================================================================
def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float, scale=1000, eps=1e-6):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


# =================================================================
# LisaMetaModel & LisaModel
# =================================================================
class LisaMetaModel:
    def __init__(self, config, **kwargs):
        super(LisaMetaModel, self).__init__(config)
        self.config = config
        self.sam_in_channels = kwargs.get("sam_in_channels", 4)

        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            self.initialize_lisa_modules(self.config)

    def initialize_lisa_modules(self, config):
        self.visual_model = build_sam_vit_h(self.vision_pretrained)

        for param in self.visual_model.parameters():
            param.requires_grad = False

        print(f"Converting SAM to Side-Tuned Model (In: {self.sam_in_channels}, Side: {self.sam_in_channels})")

        side_channels = self.sam_in_channels
        self.visual_model.image_encoder = SideTunedImageEncoder(
            original_encoder=self.visual_model.image_encoder,
            side_in_chans=side_channels,
            fusion_freq=4
        )

        self.visual_model.image_encoder.side_network.train()
        self.visual_model.image_encoder.fusion_modules.train()

        for param in self.visual_model.image_encoder.side_network.parameters():
            param.requires_grad = True
        for param in self.visual_model.image_encoder.fusion_modules.parameters():
            param.requires_grad = True

        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True

        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True


class LisaModel(LisaMetaModel, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(LisaModel, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


# =================================================================
# LISAForCausalLM
# =================================================================
class LISAForCausalLM(LlavaLlamaForCausalLM):
    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(f"Initializing LISA with Multi-Channel Input Adapter: {self.sam_in_channels} -> 3 channels")

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower", "openai/clip-vit-large-patch14")
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")
        super().__init__(config)

        self.model = LisaModel(config, sam_in_channels=self.sam_in_channels, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        """
        [修改] 适配 Side-Tuning：砸碎 no_grad 限制，允许梯度反向传播！
        """
        dtype = self.model.visual_model.image_encoder.side_network.stem[0].weight.dtype
        pixel_values = pixel_values.to(dtype=dtype)

        image_embeddings_list = []
        for i in range(pixel_values.shape[0]):
            torch.cuda.empty_cache()

            # 🔥 没有任何无梯度的阻塞，直接前向传播
            image_embeddings = self.model.visual_model.image_encoder(pixel_values[i].unsqueeze(0))
            image_embeddings_list.append(image_embeddings)

        torch.cuda.empty_cache()
        image_embeddings = torch.cat(image_embeddings_list, 0)

        return image_embeddings

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        return self.model_forward(**kwargs)

    def model_forward(
            self,
            images: torch.FloatTensor,
            images_clip: torch.FloatTensor,
            input_ids: torch.LongTensor,
            labels: torch.LongTensor,
            attention_masks: torch.LongTensor,
            offset: torch.LongTensor,
            masks_list: List[torch.FloatTensor],
            label_list: List[torch.Tensor],
            resize_list: List[tuple],
            inference: bool = False,
            **kwargs,
    ):
        image_embeddings = self.get_visual_embs(images)
        batch_size = image_embeddings.shape[0]
        assert batch_size == len(offset) - 1

        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros((seg_token_mask.shape[0], 1)).bool().cuda(),
            ],
            dim=1,
        )
        seg_token_mask = torch.cat(
            [torch.zeros((seg_token_mask.shape[0], 255)).bool().cuda(), seg_token_mask],
            dim=1,
        )

        if inference:
            n_batch = 1
            length = input_ids.shape[0]
            assert images_clip.shape[0] == 1
            images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()

            output_hidden_states = []
            for i in range(n_batch):
                start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
                output_i = super().forward(
                    images=images_clip_extend[: end_i - start_i],
                    attention_mask=attention_masks[start_i:end_i],
                    input_ids=input_ids[start_i:end_i],
                    output_hidden_states=True,
                )
                output_hidden_states.append(output_i.hidden_states)
                torch.cuda.empty_cache()

            output_hidden_states_list = []
            output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
            output_hidden_states_list.append(output_hidden_states_level)
            output_hidden_states = output_hidden_states_list
            output = None
        else:
            images_clip_list = []
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                images_clip_i = (
                    images_clip[i]
                    .unsqueeze(0)
                    .expand(end_i - start_i, -1, -1, -1)
                    .contiguous()
                )
                images_clip_list.append(images_clip_i)
            images_clip = torch.cat(images_clip_list, dim=0)

            output = super().forward(
                images=images_clip,
                attention_mask=attention_masks,
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=True,
            )
            output_hidden_states = output.hidden_states

        hidden_states = []
        assert len(self.model.text_hidden_fcs) == 1
        hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states[-1]))
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

        if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
            diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
            if diff > 0:
                pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool, device=seg_token_mask.device)
                seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
            elif diff < 0:
                seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

        pred_embeddings = last_hidden_state[seg_token_mask]

        seg_token_counts = seg_token_mask.int().sum(-1)
        seg_token_offset = seg_token_counts.cumsum(-1)
        seg_token_offset = torch.cat(
            [torch.zeros(1).long().cuda(), seg_token_offset], dim=0
        )
        seg_token_offset = seg_token_offset[offset]

        pred_embeddings_ = []
        for i in range(len(seg_token_offset) - 1):
            start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
            pred_embeddings_.append(pred_embeddings[start_i:end_i])
        pred_embeddings = pred_embeddings_

        multimask_output = False
        pred_masks = []
        for i in range(len(pred_embeddings)):
            if pred_embeddings[i].shape[0] == 0:
                dummy_mask = torch.zeros((1, 1024, 1024)).cuda()
                pred_masks.append(dummy_mask)
                continue

            (
                sparse_embeddings,
                dense_embeddings,
            ) = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=pred_embeddings[i].unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)

            low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )
            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )
            pred_masks.append(pred_mask[:, 0])

        model_output = output
        gt_masks = masks_list

        if inference:
            return {
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
            }

        output = model_output.logits
        ce_loss = model_output.loss
        ce_loss = ce_loss * self.ce_loss_weight
        mask_bce_loss = 0
        mask_dice_loss = 0
        num_masks = 0

        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]

            if gt_mask.shape[0] != pred_mask.shape[0]:
                continue

            mask_bce_loss += (
                    sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
            )
            mask_dice_loss += (
                    dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
            )
            num_masks += gt_mask.shape[0]

        if num_masks > 0:
            mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
            mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        else:
            mask_bce_loss = torch.tensor(0.0, device=output.device, requires_grad=True)
            mask_dice_loss = torch.tensor(0.0, device=output.device, requires_grad=True)

        mask_loss = mask_bce_loss + mask_dice_loss
        loss = ce_loss + mask_loss

        return {
            "loss": loss,
            "ce_loss": ce_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
        }

    def evaluate(self, images_clip, images, input_ids, resize_list, original_size_list, max_new_tokens=32,
                 tokenizer=None, vis_save_path=None):

        side_features = []
        vit_features = []
        hooks = []

        if vis_save_path is not None:
            def side_hook(module, input, output):
                side_features.append(output[0].detach().cpu().float())

            def vit_hook(module, input, output):
                vit_features.append(output[0].detach().cpu().float())

            h1 = self.model.visual_model.image_encoder.side_network.aspp.register_forward_hook(side_hook)
            h2 = self.model.visual_model.image_encoder.original_encoder.blocks[-1].register_forward_hook(vit_hook)
            hooks.extend([h1, h2])

        with torch.no_grad():
            outputs = self.generate(
                images=images_clip,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
            output_hidden_states = outputs.hidden_states[-1]
            output_ids = outputs.sequences
            seg_token_mask = output_ids[:, 1:] == self.seg_token_idx

            hidden_states = []
            hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states))
            last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

            if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
                diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
                if diff > 0:
                    pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool,
                                      device=seg_token_mask.device)
                    seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
                elif diff < 0:
                    seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

            pred_embeddings = last_hidden_state[seg_token_mask]

            seg_token_counts = seg_token_mask.int().sum(-1)
            seg_token_offset = seg_token_counts.cumsum(-1)
            seg_token_offset = torch.cat([torch.zeros(1).long().cuda(), seg_token_offset], dim=0)

            pred_embeddings_ = []
            for i in range(len(seg_token_offset) - 1):
                start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
                pred_embeddings_.append(pred_embeddings[start_i:end_i])
            pred_embeddings = pred_embeddings_

            image_embeddings = self.get_visual_embs(images)

            multimask_output = False
            pred_masks = []
            for i in range(len(pred_embeddings)):
                if pred_embeddings[i].shape[0] == 0:
                    pred_masks.append(torch.zeros((1, resize_list[i][0], resize_list[i][1])).cuda())
                    continue

                (sparse_embeddings, dense_embeddings) = self.model.visual_model.prompt_encoder(
                    points=None, boxes=None, masks=None, text_embeds=pred_embeddings[i].unsqueeze(1),
                )
                sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
                low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                    image_embeddings=image_embeddings[i].unsqueeze(0),
                    image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=multimask_output,
                )
                pred_mask = self.model.visual_model.postprocess_masks(
                    low_res_masks,
                    input_size=resize_list[i],
                    original_size=original_size_list[i],
                )
                pred_masks.append(pred_mask[:, 0])

        if vis_save_path is not None and len(side_features) > 0:
            img_tensor = images[0].detach().cpu()
            original_rgb = img_tensor[:3].permute(1, 2, 0).cpu().float().numpy()
            original_rgb = (original_rgb - original_rgb.min()) / (original_rgb.max() - original_rgb.min() + 1e-8)
            original_rgb = (original_rgb * 255).astype(np.uint8)

            plot_feature_map(side_features[0], original_rgb, f"{vis_save_path}_side_heatmap.png", "Side Net (NIR)")
            plot_feature_map(vit_features[0], original_rgb, f"{vis_save_path}_vit_heatmap.png", "ViT Main Backbone")

            for h in hooks:
                h.remove()

        return output_ids, pred_masks

def plot_feature_map(feature_tensor, original_rgb, save_path, title="Feature Map"):
    # 针对 CNN 旁路输出 [C, H, W]
    if len(feature_tensor.shape) == 3 and feature_tensor.shape[0] < feature_tensor.shape[1]:
        heatmap = torch.mean(feature_tensor, dim=0).numpy()
    # 针对 ViT 主干输出 [H, W, C]
    elif len(feature_tensor.shape) == 3 and feature_tensor.shape[-1] > feature_tensor.shape[0]:
        heatmap = torch.mean(feature_tensor, dim=-1).numpy()
    else:
        heatmap = feature_tensor.numpy()

    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)
    heatmap = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    # 1. 确保它是 NumPy 数组，并且压平多通道 (把 256 个通道求平均，变成单通道)
    if len(heatmap_resized.shape) == 3:
        # 判断通道数 C 在前 (C, H, W) 还是在后 (H, W, C)
        if heatmap_resized.shape[0] < heatmap_resized.shape[1] and heatmap_resized.shape[0] < heatmap_resized.shape[2]:
            heatmap_2d = np.mean(heatmap_resized, axis=0)  # 对第一维(通道)求平均
        else:
            heatmap_2d = np.mean(heatmap_resized, axis=-1)  # 对最后一维(通道)求平均
    else:
        heatmap_2d = heatmap_resized

    # 强行脱掉多余的外壳，确保变成纯粹的二维 (H, W)
    heatmap_2d = np.squeeze(heatmap_2d)

    # 2. 归一化到 0.0 ~ 1.0 之间 (加 1e-8 防止除以 0)
    heatmap_norm = (heatmap_2d - np.min(heatmap_2d)) / (np.max(heatmap_2d) - np.min(heatmap_2d) + 1e-8)

    # 3. 映射到 0~255，并转换成 cv2 认识的 uint8 (现在的格式绝对是 CV_8UC1 单通道了！)
    heatmap_uint8 = np.uint8(255 * heatmap_norm)

    # 4. 终于可以安全上色了！
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    superimposed_img = heatmap_color * 0.4 + original_rgb * 0.6
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Input RGB")
    axes[0].axis('off')
    # 1. 确保把它从 GPU 转回 CPU 并且变成 numpy 数组
    if hasattr(heatmap, 'detach'):
        heatmap = heatmap.detach().cpu().float().numpy()

    # 2. 如果是 (256, 64, 64) 这样的三维多通道数据，把它拍扁求平均
    if len(heatmap.shape) == 3:
        # 沿着第 0 维度（也就是那个 256 通道）求平均值
        heatmap = np.mean(heatmap, axis=0)

    # 3. 这时候 heatmap 变成了干净的 (64, 64)，可以安全画图了！
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title(title)
    axes[1].axis('off')
    axes[2].imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Superimposed")
    axes[2].axis('off')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)  # dpi=150兼顾清晰和速度
    plt.close(fig)


# =================================================================
# Scheme 3: Side-Tuning Modules
# =================================================================

class ASPP(nn.Module):
    """
    空洞空间卷积池化金字塔 (Atrous Spatial Pyramid Pooling)
    用于提取多尺度上下文特征。
    """

    def __init__(self, in_channels, out_channels, dilations=[3, 6]):
        super(ASPP, self).__init__()
        # 1. 1x1 Conv (保留原始感受野)
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 2. 3x3 Conv, dilation=dilations[0] (中等感受野)
        self.aspp2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilations[0], dilation=dilations[0], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 3. 3x3 Conv, dilation=dilations[1] (大感受野)
        self.aspp3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # 4. 全局平均池化 (获取全局图像级上下文)
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GELU()
        )
        # 5. 融合投影层
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout(0.1)  # 稍微加点 Dropout 防止过拟合
        )

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.global_avg_pool(x)
        # 将全局池化特征上采样回原来的空间尺寸
        x4 = x4.expand(-1, -1, x.shape[2], x.shape[3])

        # 在通道维度拼接
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)
        return self.project(x_concat)


class SpectralSideNetwork(nn.Module):
    """
    结合 CNN 逐步下采样与 ASPP 多尺度特征提取
    """

    def __init__(self, in_chans=1, embed_dim=1280):
        super().__init__()

        # 遥感专属：光谱感知通道注意力，放在最前面
        self.spectral_attn = SpectralChannelAttention(in_chans=in_chans)

        # 前期特征提取：逐步下采样到 1/16，通道数扩展到 256
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        # 核心模块：ASPP 提取多尺度光谱上下文
        self.aspp = ASPP(in_channels=256, out_channels=256, dilations=[3, 6])

        # 最终映射：将通道数对齐到 ViT 的 embed_dim (1280)
        self.final_proj = nn.Conv2d(256, embed_dim, kernel_size=1)

        # Kaiming 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.spectral_attn(x)  # 波段重标定  [B, C_in, H, W]
        x = self.stem(x)  # 输出: [B, 256, H/16, W/16]
        x = self.aspp(x)  # 输出: [B, 256, H/16, W/16]
        x = self.final_proj(x)  # 输出: [B, 1280, H/16, W/16]
        return x


# class GatedFusionModule(nn.Module):
#     """
#     基于 Zero-Convolution 思想的纯净零初始化融合模块。
#     初始时不影响 SAM 主干，随着训练逐渐注入光谱特征。
#     """
#
#     def __init__(self, embed_dim):
#         super().__init__()
#         self.norm = nn.LayerNorm(embed_dim)
#         self.proj = nn.Linear(embed_dim, embed_dim)
#
#         # 👑 最核心的零初始化：强行置零权重和偏置
#         nn.init.zeros_(self.proj.weight)
#         nn.init.zeros_(self.proj.bias)
#
#     def forward(self, side_feat, main_feat):
#         target_dtype = main_feat.dtype
#         target_device = main_feat.device
#
#         # 对齐数据类型和设备
#         if side_feat.dtype != target_dtype or side_feat.device != target_device:
#             side_feat = side_feat.to(dtype=target_dtype, device=target_device)
#
#         if self.proj.weight.dtype != target_dtype:
#             self.to(dtype=target_dtype, device=target_device)
#
#         # 获取旁路投影特征
#         side_out = self.proj(self.norm(side_feat))
#
#         # 纯净相加，完美融合
#         return main_feat + side_out

class GatedFusionModule(nn.Module):
    """
    基于 Zero-Convolution 思想的门控融合模块。

    设计要点：
    1. Zero-Init：训练初期 gate ≈ 0，光谱特征完全不扰动 SAM 主干，
       随训练推进门逐渐打开，实现"渐进式"光谱注入。
    2. 真正的门控：用 sigmoid gate 代替直接残差相加，
       让模型自适应地决定每个位置注入多少光谱信息。
    3. 数据类型自动对齐：兼容 fp16/bf16 混合精度训练。
    """

    def __init__(self, embed_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Linear(embed_dim * 2, embed_dim)

        # proj 零初始化：训练开始时旁路输出为零向量
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # gate 零初始化权重 + 强负偏置
        # sigmoid(-3) ≈ 0.047，确保训练初期门几乎完全关闭
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, side_feat, main_feat):
        # 对齐数据类型和设备（兼容混合精度）
        if side_feat.dtype != main_feat.dtype or side_feat.device != main_feat.device:
            side_feat = side_feat.to(dtype=main_feat.dtype, device=main_feat.device)
        if next(self.parameters()).dtype != main_feat.dtype:
            self = self.to(dtype=main_feat.dtype, device=main_feat.device)

        # 旁路特征投影
        side_out = self.proj(self.norm(side_feat))          # [B, H, W, C]

        # 门控权重：由主干特征和旁路特征共同决定
        gate = torch.sigmoid(
            self.gate(torch.cat([main_feat, side_out], dim=-1))
        )                                                    # [B, H, W, C]，值域 (0, 1)

        # 记录当前批次的门控权重，供可视化工具调用
        self.current_gate = gate.detach().mean()
        # 门控残差融合
        return main_feat + gate * side_out


class SideTunedImageEncoder(nn.Module):
    def __init__(self, original_encoder, side_in_chans=1, fusion_freq=4):
        super().__init__()
        self.original_encoder = original_encoder
        self.img_size = original_encoder.img_size

        self.embed_dim = original_encoder.patch_embed.proj.out_channels
        self.fusion_freq = fusion_freq

        self.side_network = SpectralSideNetwork(in_chans=side_in_chans, embed_dim=self.embed_dim)

        num_blocks = len(original_encoder.blocks)
        num_fusions = (num_blocks + fusion_freq - 1) // fusion_freq
        self.fusion_modules = nn.ModuleList([
            GatedFusionModule(self.embed_dim) for _ in range(num_fusions)
        ])

        # 冻结原始参数
        for param in self.original_encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        rgb = x[:, :3, :, :]
        # 直接传入整个多通道数据，side_network 内部会先做通道注意力重标定，再提取特征
        spectral = x

        x_rgb = self.original_encoder.patch_embed(rgb)
        if self.original_encoder.pos_embed is not None:
            x_rgb = x_rgb + self.original_encoder.pos_embed

        # ==========================================================
        # 👑 关键补丁：
        # 因为原始主干（patch_embed）被冻结，此时 x_rgb 的 requires_grad 为 False。
        # PyTorch 的 checkpoint 要求输入张量必须能计算梯度，否则会直接报错退出。
        # 这里手动开启梯度追踪，不会影响冻结的主干，但能确保梯度顺利流向你的旁路！
        # ==========================================================
        if self.training and not x_rgb.requires_grad:
            x_rgb.requires_grad_(True)

        x_spectral = self.side_network(spectral)
        x_spectral = x_spectral.permute(0, 2, 3, 1)  # [B, 64, 64, 1280]

        target_dtype = x_rgb.dtype
        target_device = x_rgb.device
        if x_spectral.dtype != target_dtype or x_spectral.device != target_device:
            x_spectral = x_spectral.to(dtype=target_dtype, device=target_device)

        fusion_idx = 0
        for i, blk in enumerate(self.original_encoder.blocks):
            # ==========================================================
            # 🛠 修改点：使用 checkpoint 用时间换显存
            # use_reentrant=False 是 PyTorch 2.0+ 推荐的安全写法
            # ==========================================================
            x_rgb = checkpoint(blk, x_rgb, use_reentrant=False)

            if (i + 1) % self.fusion_freq == 0:
                if fusion_idx < len(self.fusion_modules):
                    x_rgb = self.fusion_modules[fusion_idx](side_feat=x_spectral, main_feat=x_rgb)
                    fusion_idx += 1

        x_rgb = self.original_encoder.neck(x_rgb.permute(0, 3, 1, 2))
        return x_rgb


# =================================================================
# Loss Functions
# =================================================================
def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float, scale=1000, eps=1e-6):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


# =================================================================
# LisaMetaModel & LisaModel
# =================================================================
class LisaMetaModel:
    def __init__(self, config, **kwargs):
        super(LisaMetaModel, self).__init__(config)
        self.config = config
        self.sam_in_channels = kwargs.get("sam_in_channels", 4)

        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            self.initialize_lisa_modules(self.config)

    def initialize_lisa_modules(self, config):
        self.visual_model = build_sam_vit_h(self.vision_pretrained)

        for param in self.visual_model.parameters():
            param.requires_grad = False

        print(f"Converting SAM to Side-Tuned Model (In: {self.sam_in_channels}, Side: {self.sam_in_channels})")

        side_channels = self.sam_in_channels
        self.visual_model.image_encoder = SideTunedImageEncoder(
            original_encoder=self.visual_model.image_encoder,
            side_in_chans=side_channels,
            fusion_freq=4
        )

        self.visual_model.image_encoder.side_network.train()
        self.visual_model.image_encoder.fusion_modules.train()

        for param in self.visual_model.image_encoder.side_network.parameters():
            param.requires_grad = True
        for param in self.visual_model.image_encoder.fusion_modules.parameters():
            param.requires_grad = True

        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True

        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True


class LisaModel(LisaMetaModel, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(LisaModel, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


# =================================================================
# LISAForCausalLM
# =================================================================
class LISAForCausalLM(LlavaLlamaForCausalLM):
    def __init__(self, config, **kwargs):
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.sam_in_channels = kwargs.pop("sam_in_channels", 4)
        print(f"Initializing LISA with Multi-Channel Input Adapter: {self.sam_in_channels} -> 3 channels")

        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get("vision_tower", "openai/clip-vit-large-patch14")
        else:
            config.mm_vision_tower = config.vision_tower

        self.seg_token_idx = kwargs.pop("seg_token_idx")
        super().__init__(config)

        self.model = LisaModel(config, sam_in_channels=self.sam_in_channels, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        """
        [修改] 适配 Side-Tuning：砸碎 no_grad 限制，允许梯度反向传播！
        """
        dtype = self.model.visual_model.image_encoder.side_network.stem[0].weight.dtype
        pixel_values = pixel_values.to(dtype=dtype)

        image_embeddings_list = []
        for i in range(pixel_values.shape[0]):
            torch.cuda.empty_cache()

            # 🔥 没有任何无梯度的阻塞，直接前向传播
            image_embeddings = self.model.visual_model.image_encoder(pixel_values[i].unsqueeze(0))
            image_embeddings_list.append(image_embeddings)

        torch.cuda.empty_cache()
        image_embeddings = torch.cat(image_embeddings_list, 0)

        return image_embeddings

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        return self.model_forward(**kwargs)

    def model_forward(
            self,
            images: torch.FloatTensor,
            images_clip: torch.FloatTensor,
            input_ids: torch.LongTensor,
            labels: torch.LongTensor,
            attention_masks: torch.LongTensor,
            offset: torch.LongTensor,
            masks_list: List[torch.FloatTensor],
            label_list: List[torch.Tensor],
            resize_list: List[tuple],
            inference: bool = False,
            **kwargs,
    ):
        image_embeddings = self.get_visual_embs(images)
        batch_size = image_embeddings.shape[0]
        assert batch_size == len(offset) - 1

        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros((seg_token_mask.shape[0], 1)).bool().cuda(),
            ],
            dim=1,
        )
        seg_token_mask = torch.cat(
            [torch.zeros((seg_token_mask.shape[0], 255)).bool().cuda(), seg_token_mask],
            dim=1,
        )

        if inference:
            n_batch = 1
            length = input_ids.shape[0]
            assert images_clip.shape[0] == 1
            images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()

            output_hidden_states = []
            for i in range(n_batch):
                start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
                output_i = super().forward(
                    images=images_clip_extend[: end_i - start_i],
                    attention_mask=attention_masks[start_i:end_i],
                    input_ids=input_ids[start_i:end_i],
                    output_hidden_states=True,
                )
                output_hidden_states.append(output_i.hidden_states)
                torch.cuda.empty_cache()

            output_hidden_states_list = []
            output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
            output_hidden_states_list.append(output_hidden_states_level)
            output_hidden_states = output_hidden_states_list
            output = None
        else:
            images_clip_list = []
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                images_clip_i = (
                    images_clip[i]
                    .unsqueeze(0)
                    .expand(end_i - start_i, -1, -1, -1)
                    .contiguous()
                )
                images_clip_list.append(images_clip_i)
            images_clip = torch.cat(images_clip_list, dim=0)

            output = super().forward(
                images=images_clip,
                attention_mask=attention_masks,
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=True,
            )
            output_hidden_states = output.hidden_states

        hidden_states = []
        assert len(self.model.text_hidden_fcs) == 1
        hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states[-1]))
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

        if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
            diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
            if diff > 0:
                pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool, device=seg_token_mask.device)
                seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
            elif diff < 0:
                seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

        pred_embeddings = last_hidden_state[seg_token_mask]

        seg_token_counts = seg_token_mask.int().sum(-1)
        seg_token_offset = seg_token_counts.cumsum(-1)
        seg_token_offset = torch.cat(
            [torch.zeros(1).long().cuda(), seg_token_offset], dim=0
        )
        seg_token_offset = seg_token_offset[offset]

        pred_embeddings_ = []
        for i in range(len(seg_token_offset) - 1):
            start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
            pred_embeddings_.append(pred_embeddings[start_i:end_i])
        pred_embeddings = pred_embeddings_

        multimask_output = False
        pred_masks = []
        for i in range(len(pred_embeddings)):
            if pred_embeddings[i].shape[0] == 0:
                dummy_mask = torch.zeros((1, 1024, 1024)).cuda()
                pred_masks.append(dummy_mask)
                continue

            (
                sparse_embeddings,
                dense_embeddings,
            ) = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=pred_embeddings[i].unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)

            low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )
            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )
            pred_masks.append(pred_mask[:, 0])

        model_output = output
        gt_masks = masks_list

        if inference:
            return {
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
            }

        output = model_output.logits
        ce_loss = model_output.loss
        ce_loss = ce_loss * self.ce_loss_weight
        mask_bce_loss = 0
        mask_dice_loss = 0
        num_masks = 0

        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]

            if gt_mask.shape[0] != pred_mask.shape[0]:
                continue

            mask_bce_loss += (
                    sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
            )
            mask_dice_loss += (
                    dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
            )
            num_masks += gt_mask.shape[0]

        if num_masks > 0:
            mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
            mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        else:
            mask_bce_loss = torch.tensor(0.0, device=output.device, requires_grad=True)
            mask_dice_loss = torch.tensor(0.0, device=output.device, requires_grad=True)

        mask_loss = mask_bce_loss + mask_dice_loss
        loss = ce_loss + mask_loss

        return {
            "loss": loss,
            "ce_loss": ce_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
        }

    def evaluate(self, images_clip, images, input_ids, resize_list, original_size_list, max_new_tokens=32,
                 tokenizer=None, vis_save_path=None):

        side_features = []
        vit_features = []
        hooks = []

        if vis_save_path is not None:
            def side_hook(module, input, output):
                side_features.append(output[0].detach().cpu().float())

            def vit_hook(module, input, output):
                vit_features.append(output[0].detach().cpu().float())

            h1 = self.model.visual_model.image_encoder.side_network.aspp.register_forward_hook(side_hook)
            h2 = self.model.visual_model.image_encoder.original_encoder.blocks[-1].register_forward_hook(vit_hook)
            hooks.extend([h1, h2])

        with torch.no_grad():
            outputs = self.generate(
                images=images_clip,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
            output_hidden_states = outputs.hidden_states[-1]
            output_ids = outputs.sequences
            seg_token_mask = output_ids[:, 1:] == self.seg_token_idx

            hidden_states = []
            hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states))
            last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

            if seg_token_mask.shape[1] != last_hidden_state.shape[1]:
                diff = last_hidden_state.shape[1] - seg_token_mask.shape[1]
                if diff > 0:
                    pad = torch.zeros((seg_token_mask.shape[0], diff), dtype=torch.bool,
                                      device=seg_token_mask.device)
                    seg_token_mask = torch.cat([pad, seg_token_mask], dim=1)
                elif diff < 0:
                    seg_token_mask = seg_token_mask[:, :last_hidden_state.shape[1]]

            pred_embeddings = last_hidden_state[seg_token_mask]

            seg_token_counts = seg_token_mask.int().sum(-1)
            seg_token_offset = seg_token_counts.cumsum(-1)
            seg_token_offset = torch.cat([torch.zeros(1).long().cuda(), seg_token_offset], dim=0)

            pred_embeddings_ = []
            for i in range(len(seg_token_offset) - 1):
                start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
                pred_embeddings_.append(pred_embeddings[start_i:end_i])
            pred_embeddings = pred_embeddings_

            image_embeddings = self.get_visual_embs(images)

            multimask_output = False
            pred_masks = []
            for i in range(len(pred_embeddings)):
                if pred_embeddings[i].shape[0] == 0:
                    pred_masks.append(torch.zeros((1, resize_list[i][0], resize_list[i][1])).cuda())
                    continue

                (sparse_embeddings, dense_embeddings) = self.model.visual_model.prompt_encoder(
                    points=None, boxes=None, masks=None, text_embeds=pred_embeddings[i].unsqueeze(1),
                )
                sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
                low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                    image_embeddings=image_embeddings[i].unsqueeze(0),
                    image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=multimask_output,
                )
                pred_mask = self.model.visual_model.postprocess_masks(
                    low_res_masks,
                    input_size=resize_list[i],
                    original_size=original_size_list[i],
                )
                pred_masks.append(pred_mask[:, 0])

        if vis_save_path is not None and len(side_features) > 0:
            img_tensor = images[0].detach().cpu()
            original_rgb = img_tensor[:3].permute(1, 2, 0).cpu().float().numpy()
            original_rgb = (original_rgb - original_rgb.min()) / (original_rgb.max() - original_rgb.min() + 1e-8)
            original_rgb = (original_rgb * 255).astype(np.uint8)

            plot_feature_map(side_features[0], original_rgb, f"{vis_save_path}_side_heatmap.png", "Side Net (NIR)")
            plot_feature_map(vit_features[0], original_rgb, f"{vis_save_path}_vit_heatmap.png", "ViT Main Backbone")

            for h in hooks:
                h.remove()

        return output_ids, pred_masks