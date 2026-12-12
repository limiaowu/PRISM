import math
from typing import Tuple

import torch
import torch.nn as nn


class FourierPositionEncoding(nn.Module):
    """Encode scalar coordinates at powers-of-two frequencies."""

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
    """Encode the top-left corner and scaled log width and height."""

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
    """Add a shared box embedding to the projected queries before normalization."""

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
        """Broadcast one box per image across the query dimension."""
        e_box = self.box_encoder(bbox.float()).to(t_seg.dtype)
        box_emb = self.mlp_box(e_box).unsqueeze(1)
        return self.norm(box_emb + self.w_seg(t_seg))


class SoftSpatialGate(nn.Module):
    """Multiply four soft edge functions to obtain the spatial box prior."""

    def __init__(self, alpha: float = 20.0, expand: float = 0.15):
        super().__init__()
        self.alpha = alpha
        self.expand = expand

    @torch.no_grad()
    def _expand_box(self, bbox: torch.Tensor) -> torch.Tensor:
        """Expand about the box center and clip to the image bounds."""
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
        """Return a float32 map of shape (batch, 1, height, width)."""
        H, W = hw
        device = bbox.device
        bbox = bbox.float()

        bx = self._expand_box(bbox)
        x1, y1, x2, y2 = [t.view(-1, 1, 1) for t in bx.unbind(dim=-1)]

        ys = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32)
        xs = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx = gx.unsqueeze(0)
        gy = gy.unsqueeze(0)

        a = self.alpha
        gate = (torch.sigmoid(a * (gx - x1)) *
                torch.sigmoid(a * (x2 - gx)) *
                torch.sigmoid(a * (gy - y1)) *
                torch.sigmoid(a * (y2 - gy)))
        return gate.unsqueeze(1)
