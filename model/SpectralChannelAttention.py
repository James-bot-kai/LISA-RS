import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralChannelAttention(nn.Module):
    """
    光谱感知通道注意力 (Spectral-aware Channel Attention, SPCA)

    遥感专属设计动机：
      自然图像 RGB 三通道语义高度相关（颜色），SAM/CLIP 等预训练模型
      对此已有充分建模。但遥感多光谱数据中，各波段具有明确物理含义：
        - NIR 对植被高反射，对水体强吸收
        - Red-Edge 对叶绿素浓度敏感
        - SWIR 对土壤湿度、矿物成分敏感
      不同地物类别对波段的响应差异显著。若对所有通道一视同仁地
      输入 CNN，模型需要额外学习这种物理先验，效率低且数据量不足时
      难以收敛。

    设计思路：
      1. 用全局平均池化 + 全局最大池化捕获每个波段的全图统计特性
         （植被场景下 NIR 的均值/最大值明显高于城市场景）
      2. 通过小型 MLP 学习波段间的相对重要性，输出各波段的注意力权重
      3. 权重作用于输入特征图，放大判别性波段、抑制噪声波段
      4. 整个模块参数量极小（< 1K），不影响训练效率

    和 SE-Net 的区别：
      SE-Net 是为自然图像通道冗余压缩设计的，reduction ratio 通常 16。
      SPCA 针对的是物理意义明确的少量波段（4~8通道），
      不做降维压缩，而是做波段间的相对重要性重标定。
    """

    def __init__(self, in_chans: int, reduction: int = 2):
        """
        Args:
            in_chans:  输入波段数，即 Side Network 的输入通道数（如 NIR=1, 多光谱=4）
            reduction: MLP 中间层的压缩比，默认 2（通道数少时不宜压缩太多）
        """
        super().__init__()
        mid_chans = max(in_chans // reduction, 2)  # 至少保留 2 个中间维度

        # 双路统计：平均池化捕捉整体响应，最大池化捕捉极值响应
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 共享 MLP：两路统计信息共用同一个 MLP，减少参数
        # 共享 MLP：修改 bias=True，给网络平移负数的能力！
        self.mlp = nn.Sequential(
            nn.Linear(in_chans, mid_chans, bias=True),  # 改为 True
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(mid_chans, in_chans, bias=True),  # 改为 True
        )

        # 初始化：gain=1.0 让初始输出有合理方差，sigmoid 不会全卡在 0.5
        # （原 gain=0.1 在 LoRA+ZeRO+bf16 训练下梯度更新被舍入吃掉 → SPCA 训不动）
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]，多光谱输入特征图
        Returns:
            out: [B, C, H, W]，经波段重标定后的特征图
        """
        B, C, H, W = x.shape

        # 全局平均 + 最大池化，各得到 [B, C] 的统计向量
        avg_feat = self.avg_pool(x).view(B, C)   # [B, C]
        max_feat = self.max_pool(x).view(B, C)   # [B, C]

        # 通过共享 MLP 计算注意力，两路结果相加后 sigmoid 归一化
        attn = torch.sigmoid(
            self.mlp(avg_feat) + self.mlp(max_feat)
        )
        # 记录当前批次的注意力权重，供可视化工具调用
        self.current_attn = attn.detach().mean(dim=0)# [B, C]，值域 (0, 1)

        # 通道维度广播相乘，重标定各波段特征
        out = x * attn.view(B, C, 1, 1)          # [B, C, H, W]
        return out


class SpectralSideNetwork(nn.Module):
    """
    加入 SPCA 的光谱旁路网络。

    相比原版，在 stem 第一层之前插入 SpectralChannelAttention，
    让网络在提取空间特征之前先自适应地对波段进行重标定。
    这样 stem 的第一个卷积看到的已经是"被强调过"的判别性波段，
    梯度更容易传播到有价值的光谱维度上。
    """

    def __init__(self, in_chans: int = 1, embed_dim: int = 1280):
        super().__init__()

        # ★ 遥感专属：光谱感知通道注意力，放在最前面
        self.spectral_attn = SpectralChannelAttention(in_chans=in_chans)

        # 逐步下采样到 1/16，通道数扩展到 256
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

        # ASPP 多尺度上下文
        self.aspp = ASPP(in_channels=256, out_channels=256, dilations=[3, 6])

        # 对齐到 ViT embed_dim
        self.final_proj = nn.Conv2d(256, embed_dim, kernel_size=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spectral_attn(x)   # 波段重标定  [B, C_in, H, W]
        x = self.stem(x)            # 空间下采样  [B, 256, H/16, W/16]
        x = self.aspp(x)            # 多尺度上下文 [B, 256, H/16, W/16]
        x = self.final_proj(x)      # 维度对齐    [B, embed_dim, H/16, W/16]
        return x


# ---------------------------------------------------------------
# 可视化工具：将 SPCA 的注意力权重输出为波段重要性柱状图
# 在论文 / 调试时调用，直观展示模型学到了什么
# ---------------------------------------------------------------
def visualize_spectral_attention(
    model: SpectralSideNetwork,
    x: torch.Tensor,
    band_names: list = None,
    save_path: str = None,
):
    """
    Args:
        model:      SpectralSideNetwork 实例
        x:          [1, C, H, W] 单张图输入
        band_names: 各波段名称，如 ['Red', 'Green', 'Blue', 'NIR']
        save_path:  图像保存路径，None 则直接 plt.show()
    """
    import matplotlib.pyplot as plt
    import numpy as np

    model.eval()
    with torch.no_grad():
        B, C, H, W = x.shape
        avg_feat = model.spectral_attn.avg_pool(x).view(B, C)
        max_feat = model.spectral_attn.max_pool(x).view(B, C)
        attn_weights = torch.sigmoid(
            model.spectral_attn.mlp(avg_feat) + model.spectral_attn.mlp(max_feat)
        ).squeeze(0).cpu().float().numpy()   # [C]

    if band_names is None:
        band_names = [f'Band {i+1}' for i in range(len(attn_weights))]

    fig, ax = plt.subplots(figsize=(max(4, len(attn_weights) * 1.2), 4))
    colors = ['#E8593C' if w > attn_weights.mean() else '#5DCAA5'
              for w in attn_weights]
    bars = ax.bar(band_names, attn_weights, color=colors, edgecolor='white',
                  linewidth=0.8)
    ax.axhline(attn_weights.mean(), color='#888', linestyle='--',
               linewidth=0.8, label='mean')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Attention weight')
    ax.set_title('SPCA: spectral band importance')
    ax.legend(fontsize=9)
    for bar, w in zip(bars, attn_weights):
        ax.text(bar.get_x() + bar.get_width() / 2, w + 0.02,
                f'{w:.3f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()