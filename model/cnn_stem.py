"""CNN detail features at strides 2, 4 and 8."""

import torch
import torch.nn as nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CNNPyramidEncoder(nn.Module):
    """Lightweight raw-image pyramid at strides 2, 4 and 8."""

    def __init__(self, channels=(64, 96, 128)):
        super().__init__()
        c2, c4, c8 = channels
        self.stage2 = nn.Sequential(
            nn.Conv2d(3, c2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            _ResidualBlock(c2),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(c2, c4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c4),
            nn.GELU(),
            _ResidualBlock(c4),
        )
        self.stage8 = nn.Sequential(
            nn.Conv2d(c4, c8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c8),
            nn.GELU(),
            _ResidualBlock(c8),
            _ResidualBlock(c8),
        )

    def forward(self, image: torch.Tensor):
        c2 = self.stage2(image)
        c4 = self.stage4(c2)
        c8 = self.stage8(c4)
        return {"stride2": c2, "stride4": c4, "stride8": c8}
