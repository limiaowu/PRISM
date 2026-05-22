# =============================================================================
# model/spatial_injector.py
# Multi-scale Spatial Feature Injection (Qwen3-VL-Seg 论文 §3.2.1, Eq.2-4).
#
# 实现:
#   底层 l = 1..L-1:
#       X₀^(l) = Conv1×1(F_vis^l)                                       (Eq.2)
#       F̃_l   = X₀^(l) + s · GELU(DWConv(GroupNorm(X₀^(l))))            (Eq.3)
#   顶层 l = L (仅投影, 无空间偏置分支):
#       F̃_L   = Conv1×1(F_vis^L)
#   融合:
#       F_fuse = φ_fuse(F̃_1 ⊕ … ⊕ F̃_L)                                  (Eq.4)
#
# 顶层只过 Projector 的原因 (按论文 §3.2.1): 顶层 ViT 特征已是语义最浓的,
# 不需要额外注入局部空间偏置; 仅做维度对齐 (1152 → 256) 即可参与 concat.
# =============================================================================
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class _PerLayerInjector(nn.Module):
    """l = 1..L-1 层: 1×1 投影 + DWConv 空间偏置分支 (Eq.2-3)."""

    def __init__(self, in_dim: int, embed_dim: int, s_init: float = 1e-3):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(16, embed_dim)
        self.dwconv = nn.Conv2d(
            embed_dim, embed_dim, kernel_size=3, padding=1,
            groups=embed_dim, bias=False,
        )
        # 可学习 scalar, init≈0 → 初始等价于纯投影
        self.s = nn.Parameter(torch.tensor(s_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.proj(x)
        bias = self.s * F.gelu(self.dwconv(self.gn(x0)))
        return x0 + bias


class _TopLayerProjector(nn.Module):
    """l = L 层: 仅 1×1 投影 (Eq.2)."""

    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SpatialFeatureInjector(nn.Module):
    """
    多层 ViT hook 特征 → F_fuse.

    Args:
        hook_layers : ViT block 索引列表, 顺序按浅→深; 最后一个视为顶层 L
        in_dim      : ViT 隐层维度 (Qwen3.5-VL = 1152)
        embed_dim   : decoder 隐层维度 (256)
        target_size : 各样本统一对齐到 (target_size, target_size). Qwen smart_resize
                      保比例 → 各样本原始 grid_thw 不同, 不对齐会让 batch cat 失败.
                      默认 64 与 BoxGuidedMaskDecoder.mem_size 对齐.
    """

    def __init__(
            self,
            hook_layers: List[int],
            in_dim: int = 1152,
            embed_dim: int = 256,
            s_init: float = 1e-3,
            target_size: int = 64,
    ):
        super().__init__()
        assert len(hook_layers) >= 2, "Requires at least 2 layers of hooks (L-1 bottom layers + 1 top layer)."
        self.hook_layers = hook_layers
        self.target_size = target_size
        # 底层 L-1 个 → DWConv 注入器
        self.injectors = nn.ModuleList([
            _PerLayerInjector(in_dim, embed_dim, s_init)
            for _ in range(len(hook_layers) - 1)
        ])
        # 顶层 1 个 → 仅投影
        self.top_proj = _TopLayerProjector(in_dim, embed_dim)

        # φ_fuse: concat(L × embed_dim) → embed_dim
        fused_in_ch = len(hook_layers) * embed_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_in_ch, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
        )

    # ── 工具方法 ──────────────────────────────────────────────────────────

    @staticmethod
    def _extract_single(
            feat_seq: torch.Tensor, offset: int, t: int, h: int, w: int,
    ) -> torch.Tensor:
        """(total_seq, C)[offset: offset+t·h·w] → (1, C, h, w)."""
        feat = feat_seq[offset: offset + t * h * w]
        if t > 1:
            feat = feat.reshape(t, h * w, -1).mean(0)
        return feat.reshape(h, w, -1).permute(2, 0, 1).unsqueeze(0)

    @staticmethod
    def _compute_offset(grid_thw: torch.Tensor, b: int) -> int:
        return sum(
            int(grid_thw[i, 0]) * int(grid_thw[i, 1]) * int(grid_thw[i, 2])
            for i in range(b)
        )

    def forward(
            self,
            vit_feats: Dict[int, torch.Tensor],
            grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        out = []
        bottom_layers = self.hook_layers[:-1]
        top_layer = self.hook_layers[-1]
        tgt = (self.target_size, self.target_size)

        for b in range(grid_thw.shape[0]):
            t, h, w = [int(x) for x in grid_thw[b].tolist()]
            offset = self._compute_offset(grid_thw, b)

            layer_feats = []
            # 底层 L-1 个: DWConv 注入
            for i, li in enumerate(bottom_layers):
                feat = self._extract_single(vit_feats[li], offset, t, h, w)
                layer_feats.append(self.injectors[i](feat))
            # 顶层: 仅投影
            top_feat = self._extract_single(vit_feats[top_layer], offset, t, h, w)
            layer_feats.append(self.top_proj(top_feat))

            concat = torch.cat(layer_feats, dim=1)
            fused = self.fuse(concat)                  # (1, D, h, w)
            # 对齐到统一 target_size, 跨样本能直接 cat
            if fused.shape[-2:] != tgt:
                fused = F.interpolate(
                    fused, size=tgt, mode="bilinear", align_corners=False,
                )
            out.append(fused)
        return torch.cat(out, dim=0)                   # (B, D, tgt, tgt)
