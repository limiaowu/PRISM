# =============================================================================
# model/decoder.py
# BoxGuidedMaskDecoder —— Qwen3-VL-Seg 风格 mask decoder.
#
# 论文章节 / 公式映射 (Qwen3-VL-Seg, arXiv 2605.07141):
#   §3.2.1  Eq.6   F_mem = T_mm' + F_fuse + P_mem     (本实现完整支持 T_mm)
#   §3.2.2  Eq.9   Q_seg^(0) = LN(MLP_box(E_box) + W_seg·T_seg)
#           Eq.10  Q_seg^(1) = Decoder(Q_seg^(0), F_mem)
#   §3.2.3  Eq.12  M(x,y) = σ(α(x-x₁'))·σ(α(x₂'-x))·σ(α(y-y₁'))·σ(α(y₂'-y))
#           Eq.13  F_up    = Upsample(F_fuse)             (2-stage PixelShuffle)
#           Eq.14  F_pixel = F_up ⊕ (M(x,y) ⊙ F_cnn)
#   §3.2.4  Eq.15  M^(1)   = Ψ(Q_seg^(1), F_pixel)
#           Eq.16  F_tar   = Σ(σ(M^(1)) ⊙ F_pixel) / Σ σ(M^(1))
#           Eq.17  Q_seg^(2) = LN(Q_seg^(1) + φ_ref(F_tar))
#           Eq.18  M^(2)   = Ψ(Q_seg^(2), F_pixel)
#           Eq.20  ŝ_IoU   = W_IoU · Q_seg^(2)
# =============================================================================
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_prior import BoxQueryFusion, SoftSpatialGate


# =============================================================================
# Two-way attention block (SAM2 / Mask2Former 风格)
# =============================================================================

class TwoWayBlock(nn.Module):
    """
    每层 4 步:
      1. queries 自注意
      2. queries → memory cross-attn        (更新 queries)
      3. queries FFN
      4. memory → queries cross-attn        (更新 memory)
    双向更新很关键: 单向时 memory 是 query-无关的, 多目标场景 dot product
    无法区分 query-specific mask, cIoU 会卡在很低的水平.
    """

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


# =============================================================================
# Box-guided mask decoder
# =============================================================================

class BoxGuidedMaskDecoder(nn.Module):
    """
    输入:
        f_fuse      : (B, D, H, W)              已在 PRISMModel 中合成 (F_fuse + T_mm')
        f_cnn       : (B, C_cnn, H_pix, W_pix)  CNNStem 输出
        t_seg       : (B, M, D)                 ContextQueryExtractor 输出
        bbox_norm   : (B, 4) ∈ [0, 1]           归一化 bbox (x1, y1, x2, y2)
    输出 (dict):
        mask_logits     : (B, H_pix, W_pix)     最终 mask (Eq.18 二次 refine 后)
        mask_logits_aux : (B, H_pix, W_pix)     第一遍 mask (Eq.15, 辅助监督)
        iou_pred        : (B,)                  IoU 置信度 (Eq.20)
    """

    def __init__(
            self,
            embed_dim: int = 256,
            num_heads: int = 8,
            num_layers: int = 2,
            mem_size: int = 64,
            cnn_channels: int = 32,
            fourier_freqs: int = 10,
            use_iterative_refine: bool = True,
            gate_alpha: float = 20.0,
            gate_expand: float = 0.15,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.mem_size = mem_size
        self.use_iterative_refine = use_iterative_refine

        # 2D 可学习 P_mem (factorized row + col)
        self.pos_row = nn.Parameter(torch.empty(1, embed_dim, mem_size, 1))
        self.pos_col = nn.Parameter(torch.empty(1, embed_dim, 1, mem_size))
        nn.init.trunc_normal_(self.pos_row, std=0.02)
        nn.init.trunc_normal_(self.pos_col, std=0.02)

        # mask token: 首个 object query, 携带 box prior
        self.mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Box prior 融合 (Eq.9)
        self.box_query_fusion = BoxQueryFusion(
            embed_dim=embed_dim, num_freqs=fourier_freqs,
        )

        # Soft spatial gate (Eq.12)
        self.gate = SoftSpatialGate(alpha=gate_alpha, expand=gate_expand)

        # Transformer decoder (Eq.10): 双向更新 queries / memory
        self.decoder_layers = nn.ModuleList([
            TwoWayBlock(embed_dim, num_heads)
            for _ in range(num_layers)
        ])

        # Final cross-attn 让 mask_token 看一次最新 memory
        self.final_q_norm = nn.LayerNorm(embed_dim)
        self.final_cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.final_norm = nn.LayerNorm(embed_dim)

        # Pixel Shuffle 上采样 (Eq.13): F_fuse 64×64 → F_up 256×256
        up1_ch = embed_dim // 2     # 128
        up2_ch = embed_dim // 4     # 64
        self.upsample = nn.Sequential(
            nn.Conv2d(embed_dim, up1_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
            nn.GroupNorm(16, up1_ch),
            nn.GELU(),
            nn.Conv2d(up1_ch, up2_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
            nn.GroupNorm(16, up2_ch),
            nn.GELU(),
        )

        # Pixel fusion (Eq.14): concat(F_up, gated_F_cnn) → reduce
        pix_in = up2_ch + cnn_channels
        pix_out = up2_ch
        self.pixel_fuse = nn.Sequential(
            nn.Conv2d(pix_in, pix_out, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, pix_out),
            nn.GELU(),
            nn.Conv2d(pix_out, pix_out, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, pix_out),
            nn.GELU(),
        )

        # Hyper-MLP: mask_emb → pixel kernel
        self.mask_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, pix_out),
        )

        # Iterative refine (Eq.17)
        if use_iterative_refine:
            self.refine_proj = nn.Sequential(
                nn.Linear(pix_out, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.refine_norm = nn.LayerNorm(embed_dim)

        # IoU head (Eq.20)
        self.iou_head = nn.Linear(embed_dim, 1)

    # ── helpers ───────────────────────────────────────────────────────────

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
        """Eq.15/18: M_logit = Ψ(Q_seg, F_pixel)."""
        kernel = self.mask_mlp(mask_emb)
        return torch.einsum("bc,bchw->bhw", kernel, f_pixel)

    # ── forward ───────────────────────────────────────────────────────────

    def forward(
            self,
            f_fuse: torch.Tensor,
            f_cnn: torch.Tensor,
            t_seg: torch.Tensor,
            bbox_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, D, H, W = f_fuse.shape

        # (1) Q_seg^(0) (Eq.9): mask_token + t_seg, 全部加上 box prior
        mask_tok = self.mask_token.to(t_seg.dtype).expand(B, 1, D)
        all_q = torch.cat([mask_tok, t_seg], dim=1)               # (B, 1+M, D)
        all_q = self.box_query_fusion(bbox_norm, all_q)

        # (2) F_mem (Eq.6): F_fuse 上已含 T_mm', 这里只加 P_mem
        pos = self._get_pos_embed(H, W).to(f_fuse.dtype)
        f_mem = (f_fuse + pos).flatten(2).transpose(1, 2)         # (B, H·W, D)

        # (3) Transformer decoder (Eq.10)
        for layer in self.decoder_layers:
            all_q, f_mem = layer(all_q, f_mem)
        qn = self.final_q_norm(all_q)
        attn, _ = self.final_cross_attn(qn, f_mem, f_mem, need_weights=False)
        all_q = self.final_norm(all_q + attn)
        mask_emb = all_q[:, 0]

        # (4) 上采样 (Eq.13)
        f_mem_spatial = f_mem.transpose(1, 2).reshape(B, D, H, W)
        f_up = self.upsample(f_mem_spatial)
        H_pix, W_pix = f_up.shape[-2:]

        # (5) Soft spatial gate + pixel fusion (Eq.12, 14)
        if f_cnn.shape[-2:] != (H_pix, W_pix):
            f_cnn = F.interpolate(
                f_cnn, size=(H_pix, W_pix),
                mode="bilinear", align_corners=False,
            )
        gate = self.gate(bbox_norm, (H_pix, W_pix)).to(f_up.dtype)
        f_pixel = self.pixel_fuse(torch.cat([f_up, gate * f_cnn], dim=1))

        # (6) First-pass mask (Eq.15)
        mask_logits_1 = self._predict_mask(mask_emb, f_pixel)

        if not self.use_iterative_refine:
            iou_pred = self.iou_head(mask_emb).squeeze(-1)
            return {
                "mask_logits":     mask_logits_1,
                "mask_logits_aux": mask_logits_1,
                "iou_pred":        iou_pred,
            }

        # (7) Target-aware pooling + refine (Eq.16-17)
        soft = torch.sigmoid(mask_logits_1.float()).unsqueeze(1).to(f_pixel.dtype)
        weight_sum = soft.sum(dim=(-2, -1)) + 1e-6
        f_tar = (soft * f_pixel).sum(dim=(-2, -1)) / weight_sum
        mask_emb_2 = self.refine_norm(mask_emb + self.refine_proj(f_tar))

        # (8) Second-pass mask (Eq.18)
        mask_logits_2 = self._predict_mask(mask_emb_2, f_pixel)
        iou_pred = self.iou_head(mask_emb_2).squeeze(-1)
        return {
            "mask_logits":     mask_logits_2,
            "mask_logits_aux": mask_logits_1,
            "iou_pred":        iou_pred,
        }
