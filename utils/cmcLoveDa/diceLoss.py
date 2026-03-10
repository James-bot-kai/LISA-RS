import torch
import torch.nn.functional as F


def dice_loss(pred, target, smooth=1e-6):
    """
    Binary Dice Loss
    Args:
        pred: 预测 logits [B, 1, H, W] 或 [B, H, W]
        target: binary mask [B, 1, H, W] 或 [B, H, W]，值为 0.0/1.0
        smooth: 平滑项
    Returns:
        dice_loss: 标量
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)

    # 使用 sigmoid（因为是 binary）
    pred = torch.sigmoid(pred)

    # Flatten
    pred = pred.contiguous().view(pred.size(0), -1)
    target = target.contiguous().view(target.size(0), -1)

    intersection = (pred * target).sum(dim=1)
    cardinality = (pred + target).sum(dim=1)

    dice_score = (2. * intersection + smooth) / (cardinality + smooth)
    return 1. - dice_score.mean()