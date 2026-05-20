# =============================================================================
# model/box_prior.py
# Box prior 工具集 (Qwen3-VL-Seg 论文 §3.2.2 + §3.2.3).
#
# 实现:
#   FourierPositionEncoding   γ(v) NeRF 风格 sin/cos 编码
#   BoxFourierEncoder         Eq.8   E_box = γ(x1)⊕γ(y1)⊕γ(0.2·log w + 0.5)
#                                          ⊕γ(0.2·log h + 0.5)
#   BoxQueryFusion            Eq.9   Q_seg^(0) = LN(MLP_box(E_box) + W_seg·T_seg)
#   SoftSpatialGate           Eq.12  M(x,y) = σ(α(x-x₁'))·σ(α(x₂'-x))
#                                          ·σ(α(y-y₁'))·σ(α(y₂'-y))   α=20
# =============================================================================
import math
from typing import Tuple

import torch
import torch.nn as nn


class FourierPositionEncoding(nn.Module):
    """
    NeRF 风格 Fourier PE: γ(v) = [sin(f_k·v), cos(f_k·v)]_{k=0..K-1}.

    freqs 在对数轴均匀分布: f_k = π · 2^k, k=0..num_freqs-1.
    输入 v ∈ [0, 1] 时, 最高频率 π·2^(K-1) 提供精细分辨率.
    """

    def __init__(self, num_freqs: int = 10):
        super().__init__()
        freqs = math.pi * (2.0 ** torch.arange(num_freqs, dtype=torch.float32))
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return 2 * self.freqs.numel()

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """v: (...) → (..., 2·num_freqs)."""
        phase = v.unsqueeze(-1) * self.freqs.to(v.dtype)
        return torch.cat([phase.sin(), phase.cos()], dim=-1)


class BoxFourierEncoder(nn.Module):
    """
    Eq.8: E_box = γ(x1) ⊕ γ(y1) ⊕ γ(0.2·log w + 0.5) ⊕ γ(0.2·log h + 0.5).

    bbox 归一化到 [0, 1]^4 (x1, y1, x2, y2).
    log 变换增强对尺度变化的鲁棒性.
    """

    def __init__(self, num_freqs: int = 10):
        super().__init__()
        self.pe = FourierPositionEncoding(num_freqs)

    @property
    def out_dim(self) -> int:
        return 4 * self.pe.out_dim

    def forward(self, bbox: torch.Tensor) -> torch.Tensor:
        """bbox: (B, 4) → (B, 4·2·num_freqs)."""
        x1, y1, x2, y2 = bbox.unbind(dim=-1)
        w = (x2 - x1).clamp(min=1e-6)
        h = (y2 - y1).clamp(min=1e-6)
        log_w = 0.2 * torch.log(w) + 0.5
        log_h = 0.2 * torch.log(h) + 0.5
        return torch.cat([
            self.pe(x1), self.pe(y1), self.pe(log_w), self.pe(log_h),
        ], dim=-1)


class BoxQueryFusion(nn.Module):
    """
    Eq.9: Q_seg^(0) = LN(MLP_box(E_box) + W_seg · T_seg).

    box prior 通过 MLP_box 映射到 embed_dim 后, 按 broadcast 加到每个 query.
    W_seg 是 t_seg 的线性投影 (in/out dim 都是 embed_dim, 因为 t_seg 已 project).
    """

    def __init__(
            self,
            embed_dim: int = 256,
            num_freqs: int = 10,
            mlp_hidden: int = 512,
    ):
        super().__init__()
        self.box_encoder = BoxFourierEncoder(num_freqs)
        self.mlp_box = nn.Sequential(
            nn.Linear(self.box_encoder.out_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, embed_dim),
        )
        self.w_seg = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, bbox: torch.Tensor, t_seg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bbox  : (B, 4)  归一化 [0,1] bbox
            t_seg : (B, M, D)  来自 ContextQueryExtractor 等的 query 张量
        Returns:
            Q_seg^(0): (B, M, D)
        """
        # bbox 必须用 fp32 算 log 稳定, 然后 cast 回 t_seg.dtype
        e_box = self.box_encoder(bbox.float()).to(t_seg.dtype)   # (B, 4·PE)
        box_emb = self.mlp_box(e_box).unsqueeze(1)               # (B, 1, D)
        return self.norm(box_emb + self.w_seg(t_seg))            # (B, M, D)


class SoftSpatialGate(nn.Module):
    """
    Eq.12: M(x,y) = σ(α(x-x₁')) · σ(α(x₂'-x)) · σ(α(y-y₁')) · σ(α(y₂'-y))

    box 先按 expand=0.15 (15%) 扩大边界, 容忍定位误差.
    α=20 配合归一化坐标 [0,1] → 过渡带宽约 1/20=0.05, 即 5% 图宽.

    所有计算用 fp32 (sigmoid 在 bf16 下数值精度差), 输出后 cast 回 caller dtype.
    """

    def __init__(self, alpha: float = 20.0, expand: float = 0.15):
        super().__init__()
        self.alpha = alpha
        self.expand = expand

    @torch.no_grad()
    def _expand_box(self, bbox: torch.Tensor) -> torch.Tensor:
        """(B, 4) bbox → expand 后的 (B, 4), clamp 到 [0, 1]."""
        x1, y1, x2, y2 = bbox.unbind(dim=-1)
        w, h = (x2 - x1), (y2 - y1)
        half = self.expand / 2.0
        return torch.stack([
            (x1 - half * w).clamp(0.0, 1.0),
            (y1 - half * h).clamp(0.0, 1.0),
            (x2 + half * w).clamp(0.0, 1.0),
            (y2 + half * h).clamp(0.0, 1.0),
        ], dim=-1)

    def forward(self, bbox: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            bbox : (B, 4) 归一化 [0,1]
            hw   : 输出 (H, W) 像素分辨率
        Returns:
            gate : (B, 1, H, W) ∈ (0, 1), fp32
        """
        H, W = hw
        device = bbox.device
        bbox = bbox.float()

        bx = self._expand_box(bbox)
        x1, y1, x2, y2 = [t.view(-1, 1, 1) for t in bx.unbind(dim=-1)]

        ys = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32)
        xs = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx = gx.unsqueeze(0)   # (1, H, W)
        gy = gy.unsqueeze(0)

        a = self.alpha
        gate = (torch.sigmoid(a * (gx - x1)) *
                torch.sigmoid(a * (x2 - gx)) *
                torch.sigmoid(a * (gy - y1)) *
                torch.sigmoid(a * (y2 - gy)))
        return gate.unsqueeze(1)  # (B, 1, H, W)
