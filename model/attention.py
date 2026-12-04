"""Self-attention, written the plain, unfused way.

This file is the PyTorch BASELINE that the CUDA kernels are later compared with,
so it deliberately does each step as a separate tensor operation and
materializes the full (T, T) score matrix. Do not "optimize" it.

Idea: every token asks a question (query), every token advertises what it holds
(key), and the answer is a weighted average of what tokens hold (value). The
weight of token j for token i is how well query_i matches key_j.
"""

import torch
from torch import nn


class SelfAttention(nn.Module):
    """One attention head. With causal=False every token sees every other token;
    with causal=True (what GPT-2 uses) token i sees only tokens 0..i."""

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False, causal: bool = False) -> None:
        super().__init__()
        self.d_out = d_out
        self.causal = causal
        # Three separate learned projections of the same input x.
        # (Same names as the reference, so weights can be copied across.)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        # x: (B, T, d_in)
        q = self.W_query(x)  # (B, T, d_out)
        k = self.W_key(x)  # (B, T, d_out)
        v = self.W_value(x)  # (B, T, d_out)

        # scores[b, i, j] = q_i . k_j : how much token i attends to token j.
        scores = q @ k.transpose(-2, -1)  # (B, T, T)

        # Scale by sqrt(d_out). A dot product of d random numbers has variance
        # ~d, so without this the scores get large, softmax saturates to
        # one-hot, and its gradient vanishes.
        scores = scores / self.d_out**0.5  # (B, T, T)

        if self.causal:
            # GPT-2 is trained to predict the NEXT token, so token i must not see
            # tokens j > i (that would be reading the answer). True marks the
            # forbidden cells: strictly above the diagonal (j > i).
            T = x.shape[1]
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            # -inf, not 0: softmax turns exp(-inf) into exactly 0 weight, and the
            # remaining entries of the row still renormalize to sum to 1.
            # (A score of 0 would give exp(0) = 1, a LARGE weight.)
            # The diagonal is never masked, so no row is all -inf (no NaN).
            scores = scores.masked_fill(future, float("-inf"))

        # Softmax over the LAST dim (j): each row i becomes a probability
        # distribution over the tokens it attends to.
        weights = torch.softmax(scores, dim=-1)  # (B, T, T), rows sum to 1

        # Each output is a weighted average of the value vectors.
        out = weights @ v  # (B, T, d_out)
        return (out, weights) if return_weights else out
