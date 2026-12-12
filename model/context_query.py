import torch
import torch.nn as nn
import torch.nn.functional as F


class _FFN(nn.Module):
    """Position-wise GELU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DecoderLayer(nn.Module):
    """Pre-normalized self-attention, cross-attention and feed-forward block."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.self_attn  = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn = _FFN(embed_dim, ffn_dim)

    def forward(
            self,
            queries: torch.Tensor,
            context: torch.Tensor,
            ctx_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm1(queries)
        attn_out, _ = self.self_attn(normed, normed, normed)
        queries = queries + attn_out

        normed = self.norm2(queries)
        attn_out, _ = self.cross_attn(
            normed, context, context,
            key_padding_mask=ctx_key_padding_mask,
        )
        queries = queries + attn_out

        queries = queries + self.ffn(self.norm3(queries))
        return queries


class ContextQueryExtractor(nn.Module):
    """Pool assistant hidden states into referent queries, excluding padding."""

    def __init__(
            self,
            llm_dim: int = 4096,
            embed_dim: int = 256,
            num_queries: int = 32,
            num_heads: int = 4,
            num_layers: int = 2,
            ffn_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        ffn_dim = int(embed_dim * ffn_ratio)

        self.queries = nn.Parameter(torch.empty(num_queries, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.kv_proj = nn.Linear(llm_dim, embed_dim, bias=False)

        self.layers = nn.ModuleList([
            _DecoderLayer(embed_dim, num_heads, ffn_dim)
            for _ in range(num_layers)
        ])

        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
            self,
            context_hidden: torch.Tensor,
            ctx_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return one set of referent queries per sample."""
        B = context_hidden.shape[0]

        context = self.kv_proj(context_hidden)

        queries = self.queries.to(dtype=context.dtype).unsqueeze(0).expand(B, -1, -1)

        for layer in self.layers:
            queries = layer(queries, context, ctx_key_padding_mask)

        return self.out_norm(queries)
