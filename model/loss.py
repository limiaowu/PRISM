import torch
import torch.nn.functional as F


def seg_loss(pred: torch.Tensor, gt: torch.Tensor, focal_weight: float) -> torch.Tensor:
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

    if focal_weight == 0:
        return bce + dice

    p_t = torch.exp(-bce_pp)
    alpha_t = 0.25 * gt + 0.75 * (1.0 - gt)
    focal = (alpha_t * (1.0 - p_t) ** 2.0 * bce_pp).mean()

    return bce + dice + focal_weight * focal
