"""One GPT-2 transformer block: attention and feed-forward, each with a residual."""

import torch
from torch import nn

from model.attention import MultiHeadAttention
from model.layers import FeedForward, LayerNorm


class TransformerBlock(nn.Module):
    """x -> x + Attn(LN(x)) -> x + FFN(LN(x)).   (output shape == input shape)

    "Pre-LN" layout: LayerNorm goes BEFORE each sub-layer, inside the residual branch.
    GPT-2 does this (the original Transformer normalized after). Attribute names
    match the reference so the two models can exchange weights.
    """

    def __init__(self, emb_dim: int, n_heads: int, drop_rate: float, qkv_bias: bool) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=emb_dim, d_out=emb_dim, num_heads=n_heads, dropout=drop_rate, qkv_bias=qkv_bias
        )
        self.ff = FeedForward(emb_dim)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        # Dropout on each sub-layer's output, just before it is added back.
        self.drop_shortcut = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
        # Sub-layer 1: tokens exchange information (causal attention).
        # The residual "+ x" gives the signal and the gradient a direct path through
        # the block, which is what makes a 12+ layer stack trainable; each sub-layer
        # only has to learn a correction to its input, not the whole mapping.
        x = x + self.drop_shortcut(self.att(self.norm1(x)))  # (B, T, D)
        # Sub-layer 2: each token is processed on its own (feed-forward).
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))  # (B, T, D)
        return x
