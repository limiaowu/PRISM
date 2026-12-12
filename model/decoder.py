"""PGDP: condition the CNN pyramid on semantic and spatial priors, then refine the mask."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_prior import BoxQueryFusion, SoftSpatialGate


class _ConvFuse(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(
                out_channels, out_channels, 3, padding=1,
                groups=out_channels, bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _QueryFiLM(nn.Module):
    def __init__(self, query_dim: int, channels: int):
        super().__init__()
        self.to_affine = nn.Linear(query_dim, channels * 2)
        nn.init.zeros_(self.to_affine.weight)
        nn.init.zeros_(self.to_affine.bias)

    def forward(self, x: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        scale, bias = self.to_affine(query).chunk(2, dim=-1)
        return x * (1.0 + scale[:, :, None, None]) + bias[:, :, None, None]


class PyramidPixelDecoder(nn.Module):
    """Coarse-to-fine fusion of semantic memory and raw-image detail."""

    def __init__(
            self,
            memory_dim: int = 256,
            query_dim: int = 256,
            cnn_channels: Tuple[int, int, int] = (64, 96, 128),
    ):
        super().__init__()
        c2, c4, c8 = cnn_channels
        self.memory_proj = nn.Conv2d(memory_dim, 128, kernel_size=1, bias=False)
        self.fuse8 = _ConvFuse(128 + c8 + 2, 128)
        self.fuse4 = _ConvFuse(128 + c4 + 2, 96)
        self.fuse2 = _ConvFuse(96 + c2 + 2, 64)
        self.film8 = _QueryFiLM(query_dim, 128)
        self.film4 = _QueryFiLM(query_dim, 96)
        self.film2 = _QueryFiLM(query_dim, 64)

    @staticmethod
    def _resize(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == target.shape[-2:]:
            return x
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def forward(
            self,
            memory: torch.Tensor,
            cnn: Dict[str, torch.Tensor],
            query: torch.Tensor,
            semantic_prior: torch.Tensor,
            box_prior: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        x = self._resize(self.memory_proj(memory), cnn["stride8"])
        prior8 = self._resize(semantic_prior, cnn["stride8"])
        x = self.film8(
            self.fuse8(torch.cat([x, cnn["stride8"], prior8, box_prior["stride8"]], dim=1)),
            query,
        )
        x = self._resize(x, cnn["stride4"])
        prior4 = self._resize(semantic_prior, cnn["stride4"])
        x = self.film4(
            self.fuse4(torch.cat([x, cnn["stride4"], prior4, box_prior["stride4"]], dim=1)),
            query,
        )
        x = self._resize(x, cnn["stride2"])
        prior2 = self._resize(semantic_prior, cnn["stride2"])
        return self.film2(
            self.fuse2(torch.cat([x, cnn["stride2"], prior2, box_prior["stride2"]], dim=1)),
            query,
        )


class TwoWayBlock(nn.Module):
    """Update queries from visual memory, then update memory from queries."""

    def __init__(self, embed_dim: int, num_heads: int = 8, ffn_ratio: float = 4.0):
        super().__init__()
        hidden = int(embed_dim * ffn_ratio)

        self.q_norm_self = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.q_norm_q2i = nn.LayerNorm(embed_dim)
        self.cross_attn_q2i = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.q_norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

        self.i_norm_i2q = nn.LayerNorm(embed_dim)
        self.cross_attn_i2q = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(
            self,
            queries: torch.Tensor,
            image_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        qn = self.q_norm_self(queries)
        attn, _ = self.self_attn(qn, qn, qn, need_weights=False)
        queries = queries + attn

        qn = self.q_norm_q2i(queries)
        attn, _ = self.cross_attn_q2i(qn, image_features, image_features, need_weights=False)
        queries = queries + attn

        queries = queries + self.ffn(self.q_norm_ffn(queries))

        in_n = self.i_norm_i2q(image_features)
        attn, _ = self.cross_attn_i2q(in_n, queries, queries, need_weights=False)
        image_features = image_features + attn
        return queries, image_features


class BoxGuidedMaskDecoder(nn.Module):
    """Refine box-conditioned queries against routed memory and CNN detail."""

    def __init__(
            self,
            embed_dim: int = 256,
            num_heads: int = 8,
            num_layers: int = 2,
            mem_size: int = 64,
            fourier_freqs: int = 10,
            use_iterative_refine: bool = True,
            gate_alpha: float = 20.0,
            gate_expand: float = 0.15,
            pyramid_channels: Tuple[int, int, int] = (64, 96, 128),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.mem_size = mem_size
        self.use_iterative_refine = use_iterative_refine

        self.pos_row = nn.Parameter(torch.empty(1, embed_dim, mem_size, 1))
        self.pos_col = nn.Parameter(torch.empty(1, embed_dim, 1, mem_size))
        nn.init.trunc_normal_(self.pos_row, std=0.02)
        nn.init.trunc_normal_(self.pos_col, std=0.02)

        self.mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.box_query_fusion = BoxQueryFusion(
            embed_dim=embed_dim, num_freqs=fourier_freqs,
        )

        self.gate = SoftSpatialGate(alpha=gate_alpha, expand=gate_expand)

        self.decoder_layers = nn.ModuleList([
            TwoWayBlock(embed_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.final_q_norm = nn.LayerNorm(embed_dim)
        self.final_cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.final_norm = nn.LayerNorm(embed_dim)

        pix_out = 64
        self.pyramid_decoder = PyramidPixelDecoder(
            memory_dim=embed_dim,
            query_dim=embed_dim,
            cnn_channels=pyramid_channels,
        )

        self.mask_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, pix_out),
        )

        if use_iterative_refine:
            self.refine_proj = nn.Sequential(
                nn.Linear(pix_out, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.refine_norm = nn.LayerNorm(embed_dim)

        self.iou_head = nn.Linear(embed_dim, 1)

    def _get_pos_embed(self, H: int, W: int) -> torch.Tensor:
        row = self.pos_row
        col = self.pos_col
        if H != self.mem_size:
            row = F.interpolate(row, size=(H, 1), mode="bilinear", align_corners=False)
        if W != self.mem_size:
            col = F.interpolate(col, size=(1, W), mode="bilinear", align_corners=False)
        return row + col

    def _predict_mask(
            self, mask_emb: torch.Tensor, f_pixel: torch.Tensor,
    ) -> torch.Tensor:
        """M_logit = Ψ(Q_seg, F_pixel)."""
        kernel = self.mask_mlp(mask_emb)
        return torch.einsum("bc,bchw->bhw", kernel, f_pixel)

    def forward(
            self,
            f_fuse: torch.Tensor,
            f_cnn: Dict[str, torch.Tensor],
            t_seg: torch.Tensor,
            bbox_norm: torch.Tensor,
            semantic_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, D, H, W = f_fuse.shape

        mask_tok = self.mask_token.to(t_seg.dtype).expand(B, 1, D)
        all_q = torch.cat([mask_tok, t_seg], dim=1)
        all_q = self.box_query_fusion(bbox_norm, all_q)

        pos = self._get_pos_embed(H, W).to(f_fuse.dtype)
        f_mem = (f_fuse + pos).flatten(2).transpose(1, 2)

        for layer in self.decoder_layers:
            all_q, f_mem = layer(all_q, f_mem)
        qn = self.final_q_norm(all_q)
        attn, _ = self.final_cross_attn(qn, f_mem, f_mem, need_weights=False)
        all_q = self.final_norm(all_q + attn)
        mask_emb = all_q[:, 0]

        f_mem_spatial = f_mem.transpose(1, 2).reshape(B, D, H, W)
        semantic_prior = torch.sigmoid(semantic_logits.float()).unsqueeze(1)
        semantic_prior = semantic_prior.to(f_fuse.dtype)
        box_prior = {
            key: self.gate(bbox_norm, feature.shape[-2:]).to(feature.dtype)
            for key, feature in f_cnn.items()
        }
        f_pixel = self.pyramid_decoder(
            f_mem_spatial, f_cnn, mask_emb, semantic_prior, box_prior,
        )

        mask_logits_1 = self._predict_mask(mask_emb, f_pixel)

        if not self.use_iterative_refine:
            iou_pred = self.iou_head(mask_emb).squeeze(-1)
            return {
                "mask_logits":     mask_logits_1,
                "mask_logits_aux": mask_logits_1,
                "iou_pred":        iou_pred,
            }

        soft = torch.sigmoid(mask_logits_1.float()).unsqueeze(1).to(f_pixel.dtype)
        weight_sum = soft.sum(dim=(-2, -1)) + 1e-6
        f_tar = (soft * f_pixel).sum(dim=(-2, -1)) / weight_sum
        mask_emb_2 = self.refine_norm(mask_emb + self.refine_proj(f_tar))

        mask_logits_2 = self._predict_mask(mask_emb_2, f_pixel)
        iou_pred = self.iou_head(mask_emb_2).squeeze(-1)
        return {
            "mask_logits":     mask_logits_2,
            "mask_logits_aux": mask_logits_1,
            "iou_pred":        iou_pred,
        }
