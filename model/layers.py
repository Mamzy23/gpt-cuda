"""Small building blocks of the GPT-2 transformer: LayerNorm, GELU, FeedForward.

All written the plain, unfused way (one tensor op per line). LayerNorm in particular
is the baseline for the fused CUDA kernel later.
"""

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
