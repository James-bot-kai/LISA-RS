import torch
import torch.nn as nn
import torch.nn.functional as F


# =================================================================
# 1. Spectral Side Network (轻量级特征提取器)
# =================================================================
class SpectralSideNetwork(nn.Module):
    """
    Paper Description:
    A lightweight Convolutional Neural Network designed to extract
    modality-specific features from the spectral/infrared channel.
    It acts as a 'Side Network' parallel to the frozen ViT backbone.
    """

    def __init__(self, in_chans=1, embed_dim=1280):
        super().__init__()
        # SAM Patch Size = 16. 我们需要将 1024x1024 下采样到 64x64 (16倍)
        # 设计 4 层 stride=2 的卷积，逐步增加通道数
        self.net = nn.Sequential(
            # Stage 1: /2
            nn.Conv2d(in_chans, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            # Stage 2: /4
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            # Stage 3: /8
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU(),
            # Stage 4: /16 (Feature Alignment)
            nn.Conv2d(192, embed_dim, kernel_size=3, stride=2, padding=1),
        )

        # 初始化：使用 Kaiming 初始化保证训练初期梯度稳定
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Input: [B, 1, H, W] -> Output: [B, Embed_Dim, H/16, W/16]
        return self.net(x)


# =================================================================
# 2. Zero-Initialized Gated Fusion (门控融合模块)
# =================================================================
class GatedFusionModule(nn.Module):
    """
    Paper Description:
    A Zero-Initialized Gating mechanism that injects spectral features
    into the frozen RGB semantic space.
    Formula: F_out = F_rgb + alpha * Linear(F_spectral)
    """

    def __init__(self, embed_dim):
        super().__init__()
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

        # 关键点：可学习的门控标量，初始化为 0
        # 这保证了在 Step 0，模型完全等价于原始 SAM，不会破坏预训练分布
        self.gate_alpha = nn.Parameter(torch.zeros(1))

        # 初始化投影层
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, side_feat, main_feat):
        """
        side_feat: [B, N_patches, C] (来自 Side Network)
        main_feat: [B, N_patches, C] (来自 SAM ViT Backbone)
        """
        # 对齐 Side Feature
        side_out = self.proj(self.norm(side_feat))

        # 融合
        return main_feat + self.gate_alpha * side_out


# =================================================================
# 3. Side-Tuned Image Encoder (主包装类)
# =================================================================
class SideTunedImageEncoder(nn.Module):
    def __init__(self, original_encoder, side_in_chans=1, fusion_freq=4):
        """
        Args:
            original_encoder: SAM 的 image_encoder (ViT)
            side_in_chans: 额外通道数 (例如 1)
            fusion_freq: 融合频率。ViT-H 有 32 层，每 4 层融合一次效果较好且省显存。
        """
        super().__init__()
        self.original_encoder = original_encoder
        self.embed_dim = original_encoder.patch_embed.proj.out_channels
        self.fusion_freq = fusion_freq

        # 1. 实例化 Side Network
        self.side_network = SpectralSideNetwork(in_chans=side_in_chans, embed_dim=self.embed_dim)

        # 2. 实例化 Fusion Modules
        # 计算需要多少个融合层
        num_blocks = len(original_encoder.blocks)
        num_fusions = (num_blocks + fusion_freq - 1) // fusion_freq
        self.fusion_modules = nn.ModuleList([
            GatedFusionModule(self.embed_dim) for _ in range(num_fusions)
        ])

        # 3. 冻结原始参数
        for param in self.original_encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        # x shape: [B, 4, H, W]
        # 拆分 RGB 和 Spectral
        pixel_values_rgb = x[:, :3, :, :]  # [B, 3, H, W]
        pixel_values_spectral = x[:, 3:, :, :]  # [B, 1, H, W]

        # --- A. Main Branch (RGB) ---
        # 原始 Patch Embedding
        x_rgb = self.original_encoder.patch_embed(pixel_values_rgb)
        if self.original_encoder.pos_embed is not None:
            x_rgb = x_rgb + self.original_encoder.pos_embed

        # --- B. Side Branch (Spectral) ---
        # 提取光谱特征
        x_spectral = self.side_network(pixel_values_spectral)
        # [B, C, H, W] -> [B, H, W, C] -> [B, L, C]
        x_spectral = x_spectral.permute(0, 2, 3, 1).flatten(1, 2)

        # --- C. Deep Fusion Loop ---
        fusion_idx = 0
        for i, blk in enumerate(self.original_encoder.blocks):
            # 1. 执行原始 Block (Self-Attn -> MLP)
            x_rgb = blk(x_rgb)

            # 2. 周期性融合
            # 这里的策略是：在 Block 之后注入特征，作为下一层的补充
            if (i + 1) % self.fusion_freq == 0:
                if fusion_idx < len(self.fusion_modules):
                    x_rgb = self.fusion_modules[fusion_idx](side_feat=x_spectral, main_feat=x_rgb)
                    fusion_idx += 1

        # --- D. Neck ---
        # SAM 的 Neck 用于调整输出维度 (B, C, H, W)
        x_rgb = self.original_encoder.neck(x_rgb.permute(0, 3, 1, 2))

        return x_rgb