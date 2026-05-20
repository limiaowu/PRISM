# =============================================================================
# model/cnn_stem.py
# 浅层 CNN Stem (Qwen3-VL-Seg 论文 §3.2.3, Eq.11): F_cnn = Stem(I).
#
# 按图 2 的设计仅 2 个 Conv 块, 都 stride-2:
#   Input (B, 3, H, W) → Conv 7×7 s=2 → Conv 3×3 s=2 → (B, C, H/4, W/4)
# 这样 stem 极轻量 (~50K 参数), 同时输出步长 4, 正好与 F_up (= F_fuse 4×上采样)
# 同分辨率, 直接 concat 喂给 pixel fusion.
# =============================================================================
import torch
import torch.nn as nn


class CNNStem(nn.Module):
    """
    2-层 stride-2 conv stem: (B, 3, H, W) → (B, out_channels, H/4, W/4).
    """

    def __init__(self, out_channels: int = 32):
        super().__init__()
        mid = max(out_channels, 32)
        self.stem = nn.Sequential(
            # 第 1 个 Conv: stride-2, 大 kernel 保感受野
            nn.Conv2d(3, mid, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, mid),
            nn.GELU(),
            # 第 2 个 Conv: stride-2, 输出 out_channels
            nn.Conv2d(mid, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """image: (B, 3, H, W) ∈ [0, 1] 或归一化后; 输出与 image 同 dtype."""
        return self.stem(image)
