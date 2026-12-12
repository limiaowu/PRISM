"""Query-conditioned routing for multi-layer Qwen vision features.

The router gives the ViT branch one explicit job: predict a coarse semantic
location map for the requested target.  The map is supervised directly, while
the routed feature is injected into the post-merger memory through a
conservatively initialized residual gate.
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _LayerProjector(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(
                embed_dim, embed_dim, kernel_size=3, padding=1,
                groups=embed_dim, bias=False,
            ),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
        )
        self.spatial_scale = nn.Parameter(torch.tensor(1e-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x + self.spatial_scale * self.spatial(x)


class QueryConditionedVisionRouter(nn.Module):
    """Select ViT depths per query and produce an explicit semantic prior."""

    def __init__(
            self,
            hook_layers: List[int],
            in_dim: int,
            embed_dim: int = 256,
            align_dim: int = 128,
            target_size: int = 64,
            residual_gate_init: float = -2.0,
    ):
        super().__init__()
        if not hook_layers:
            raise ValueError("QueryConditionedVisionRouter requires hook_layers")
        self.hook_layers = list(hook_layers)
        self.target_size = target_size
        self.projectors = nn.ModuleList([
            _LayerProjector(in_dim, embed_dim) for _ in hook_layers
        ])

        self.query_norm = nn.LayerNorm(embed_dim)
        self.query_pool = nn.Linear(embed_dim, 1)
        nn.init.zeros_(self.query_pool.weight)
        nn.init.zeros_(self.query_pool.bias)
        self.layer_score = nn.Linear(embed_dim, len(hook_layers))
        nn.init.zeros_(self.layer_score.weight)
        nn.init.zeros_(self.layer_score.bias)

        self.pixel_align = nn.Conv2d(embed_dim, align_dim, kernel_size=1, bias=False)
        self.query_align = nn.Linear(embed_dim, align_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.3025851))

        self.semantic_delta = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
        )
        self.channel_gate = nn.Linear(embed_dim, embed_dim)
        self.spatial_gate = nn.Conv2d(embed_dim * 2 + 1, 1, kernel_size=1)
        nn.init.zeros_(self.channel_gate.weight)
        nn.init.constant_(self.channel_gate.bias, residual_gate_init)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    @staticmethod
    def _offset(grid_thw: torch.Tensor, index: int) -> int:
        return sum(
            int(grid_thw[i, 0]) * int(grid_thw[i, 1]) * int(grid_thw[i, 2])
            for i in range(index)
        )

    @staticmethod
    def _extract(
            sequence: torch.Tensor, offset: int, t: int, h: int, w: int,
    ) -> torch.Tensor:
        feature = sequence[offset:offset + t * h * w]
        if t > 1:
            feature = feature.reshape(t, h * w, -1).mean(dim=0)
        return feature.reshape(h, w, -1).permute(2, 0, 1).unsqueeze(0)

    def _project_layers(
            self,
            vit_features: Dict[int, torch.Tensor],
            grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        target = (self.target_size, self.target_size)
        batch_features = []
        for batch_index in range(grid_thw.shape[0]):
            t, h, w = [int(v) for v in grid_thw[batch_index].tolist()]
            offset = self._offset(grid_thw, batch_index)
            projected = []
            for projector, layer_index in zip(self.projectors, self.hook_layers):
                if layer_index not in vit_features:
                    raise RuntimeError(f"Missing hooked ViT layer {layer_index}")
                feature = self._extract(
                    vit_features[layer_index], offset, t, h, w,
                )
                feature = projector(feature)
                if feature.shape[-2:] != target:
                    feature = F.interpolate(
                        feature, size=target, mode="bilinear", align_corners=False,
                    )
                projected.append(feature)
            batch_features.append(torch.cat(projected, dim=0).unsqueeze(0))
        return torch.cat(batch_features, dim=0)

    def forward(
            self,
            vit_features: Dict[int, torch.Tensor],
            grid_thw: torch.Tensor,
            target_queries: torch.Tensor,
            tmm_memory: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        query_tokens = self.query_norm(target_queries)
        query_weights = torch.softmax(
            self.query_pool(query_tokens).squeeze(-1).float(), dim=-1,
        ).to(target_queries.dtype)
        query = (query_tokens * query_weights.unsqueeze(-1)).sum(dim=1)
        layer_weights = torch.softmax(self.layer_score(query).float(), dim=-1)
        layer_weights = layer_weights.to(target_queries.dtype)

        layers = self._project_layers(vit_features, grid_thw)
        routed = (layers * layer_weights[:, :, None, None, None]).sum(dim=1)

        pixel = F.normalize(self.pixel_align(routed).float(), dim=1)
        target = F.normalize(self.query_align(query).float(), dim=-1)
        scale = self.logit_scale.float().exp().clamp(max=100.0)
        semantic_logits = torch.einsum("bd,bdhw->bhw", target, pixel) * scale

        semantic_prob = torch.sigmoid(semantic_logits).unsqueeze(1).to(routed.dtype)
        channel_gate = self.channel_gate(query)[:, :, None, None]
        spatial_gate = self.spatial_gate(
            torch.cat([tmm_memory, routed, semantic_prob], dim=1)
        )
        gate = torch.sigmoid(channel_gate + spatial_gate)
        fused_memory = tmm_memory + gate * self.semantic_delta(routed)

        return fused_memory, semantic_logits, layer_weights
