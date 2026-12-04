"""Small building blocks of the GPT-2 transformer: LayerNorm, GELU, FeedForward.

All written the plain, unfused way (one tensor op per line). LayerNorm in particular
is the baseline for the fused CUDA kernel later.
"""

import math

import torch
from torch import nn


class LayerNorm(nn.Module):
    """Normalize each token's vector to mean 0 / variance 1, then rescale.

    Stacked layers multiply many numbers together, so activations can drift to huge
    or tiny magnitudes and training becomes unstable. LayerNorm re-centres every
    token's D numbers on every pass. Unlike BatchNorm it uses only the D numbers of
    ONE token, never other tokens or other sequences, so it behaves the same for
    any batch size and at generation time.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        # eps keeps us from dividing by ~0 when all D numbers are (almost) equal.
        self.eps = eps
        # Learned per-feature gain and offset, so the network can undo the
        # normalization where that helps. Names match the reference.
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D). Statistics are over the LAST dim only, one pair per token.
        mean = x.mean(dim=-1, keepdim=True)  # (..., 1)
        # unbiased=False: divide by D, not D-1. We are normalizing these exact D
        # numbers, not estimating a population variance. GPT-2 uses the biased one.
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (..., 1)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)  # (..., D)
        return self.scale * x_hat + self.shift  # (..., D)


class GELU(nn.Module):
    """Gaussian Error Linear Unit, tanh approximation (the one OpenAI used for GPT-2).

    A smooth cousin of ReLU: roughly x for large positive x, roughly 0 for large
    negative x, and a soft curve around 0 instead of a sharp corner. Exactly it is
    x * Phi(x) where Phi is the standard normal CDF ("keep x with probability
    Phi(x)"). The tanh formula is a cheap approximation of Phi. We must use THIS
    version, not the exact erf one, or the pretrained weights give slightly wrong
    outputs.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
        # Elementwise: output has the same shape as x. Written as separate ops on
        # purpose; a fused kernel could do all of it in one pass over memory.
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)
        return 0.5 * x * (1.0 + torch.tanh(inner))


class FeedForward(nn.Module):
    """Position-wise MLP: widen D -> 4D, GELU, shrink 4D -> D.

    Attention moves information BETWEEN tokens; this layer then processes each token
    on its own (the same two matrices are applied to every position, tokens never
    interact here). Most of a block's parameters live in this layer. The `layers`
    attribute name matches the reference so pretrained weights map across easily.
    """

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),  # expand: room to compute many features
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),  # project back so blocks can be stacked
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, T, 4D) -> (B, T, 4D) -> (B, T, D)
        return self.layers(x)
