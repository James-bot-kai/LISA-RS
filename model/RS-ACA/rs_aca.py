import torch
import torch.nn as nn
import torch.nn.functional as F


class rs_aca(nn.Module):
    def __init__(self, in_channels, out_channels=None, scales=[1, 3, 5, 7]):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.scales = scales

        # 多尺度空洞卷积分支
        self.branches = nn.ModuleList()
        for scale in scales:
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3,
                              padding=scale, dilation=scale, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True)
                )
            )

        # 融合 + 通道注意力
        self.fuse = nn.Conv2d(in_channels * (len(scales) + 1), in_channels, kernel_size=1)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, in_channels, 1),
            nn.Sigmoid()
        )

        # 可学习遥感先验 token（可选）
        self.rs_token = nn.Parameter(torch.randn(1, 1, in_channels) * 0.02)

    def forward(self, x, hw=None):
        """
        x: [B, L, C]  (L = H*W)
        hw: (H, W) e.g., (24, 24)
        """
        if hw is None:
            L = x.shape[1]
            H = W = int(L ** 0.5)
        else:
            H, W = hw

        # Reshape to 2D
        x_2d = x.transpose(1, 2).view(x.shape[0], -1, H, W)  # [B, C, H, W]

        # Original + multi-scale context
        features = [x_2d]
        for branch in self.branches:
            features.append(branch(x_2d))

        fused = torch.cat(features, dim=1)  # [B, C*(n+1), H, W]
        fused = self.fuse(fused)  # [B, C, H, W]

        # Channel attention
        attn = self.ca(fused)
        out_2d = fused * attn

        # Back to [B, L, C]
        out = out_2d.view(x.shape[0], -1, H * W).transpose(1, 2)

        # Optional: add RS token (for LLM awareness)
        # out = torch.cat([self.rs_token.expand(x.shape[0], -1, -1), out], dim=1)

        return out