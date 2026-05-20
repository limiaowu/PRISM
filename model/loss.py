# =============================================================================
# model/loss.py
# 简化的分割复合损失: BCE + Dice + 0.5 × Focal.
#
# 设计:
#   BCE 提供稳定的逐像素梯度，Dice 抗类别不平衡，Focal 挖掘难样本.
#   去掉了原先的 Boundary-weighted BCE —— baseline 不追求边缘细节，留给后续阶段.
# =============================================================================
import torch
import torch.nn.functional as F


def seg_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Args:
        pred : (B, H, W) raw logits
        gt   : (B, H, W) binary float ∈ [0, 1]
    """
    bce_pp = F.binary_cross_entropy_with_logits(pred, gt, reduction="none")
    bce = bce_pp.mean()

    p = torch.sigmoid(pred)
    num = 2.0 * (p * gt).sum(dim=(-2, -1))
    den = p.sum(dim=(-2, -1)) + gt.sum(dim=(-2, -1)) + 1e-6
    dice = (1.0 - num / den).mean()

    p_t = torch.exp(-bce_pp)
    alpha_t = 0.25 * gt + 0.75 * (1.0 - gt)
    focal = (alpha_t * (1.0 - p_t) ** 2.0 * bce_pp).mean()

    return bce + dice + 0.5 * focal
