import torch
import torch.nn as nn
import torch.nn.functional as F


class RS_ACA(nn.Module):
    def __init__(self, in_channels, out_channels=None, scales=[1, 3, 5, 7]):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.scales = scales

        # Fixed group number for stability
        num_groups = min(32, in_channels)
        if in_channels % num_groups != 0:
            num_groups = in_channels  # fallback to instance norm-like

        # 1. Multi-scale branches
        self.branches = nn.ModuleList()
        for scale in scales:
            branch = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3,
                          padding=scale, dilation=scale, bias=False),
                nn.GroupNorm(num_groups=num_groups, num_channels=in_channels),
                nn.ReLU(inplace=True)
            )
            # Only init with kaiming, no scaling
            nn.init.kaiming_normal_(branch[0].weight, mode='fan_out', nonlinearity='relu')
            self.branches.append(branch)

        # 2. Fuse
        self.fuse = nn.Conv2d(in_channels * (len(scales) + 1), in_channels, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.fuse.weight, mode='fan_out', nonlinearity='relu')
        self.fuse.weight.data *= 0.1  # Only fuse layer scaled

        # 3. Channel Attention (SE-style)
        reduction = max(in_channels // 8, 1)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        # Init CA layers
        for m in self.ca.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

        # 4. Output norm
        self.output_norm = nn.GroupNorm(num_groups=num_groups, num_channels=in_channels)

    def forward(self, x, hw=None):
        if x.dim() == 3:
            if hw is None:
                L = x.shape[1]
                H = W = int(L ** 0.5)
            else:
                H, W = hw
            x_2d = x.transpose(1, 2).view(x.shape[0], -1, H, W)
        elif x.dim() == 4:
            x_2d = x
            B, C, H, W = x.shape
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        # Optional: clamp only if necessary (remove in final version)
        # x_2d = torch.clamp(x_2d, min=-10, max=10)

        features = [x_2d]
        for branch in self.branches:
            features.append(branch(x_2d))

        fused = torch.cat(features, dim=1)
        fused = self.fuse(fused)
        attn = self.ca(fused)
        out_2d = fused * attn
        out_2d = self.output_norm(out_2d)

        # ✅ Residual connection
        out_2d = out_2d + x_2d

        if x.dim() == 3:
            return out_2d.view(x.shape[0], -1, H * W).transpose(1, 2)
        else:
            return out_2d