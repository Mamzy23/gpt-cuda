"""Token + positional embeddings: the input stage of GPT-2.

The transformer blocks only see vectors, not integers, and attention by itself
has no notion of word order. So each token id becomes the SUM of two learned vectors:

    token embedding    "which token is this?"       looked up by token id
    position embedding "where in the window is it?"  looked up by position 0..T-1

    ids (B, T) -> tok (B, T, D)
                  pos (T, D) -> broadcast over the batch
                  x = tok + pos -> dropout -> (B, T, D)
"""

import torch
from torch import nn


class GPTEmbeddings(nn.Module):
    def __init__(
        self, vocab_size: int, context_length: int, emb_dim: int, drop_rate: float = 0.0
    ) -> None:
        super().__init__()
        self.context_length = context_length
        # Each is a (rows, D) table; "embedding" is just row lookup: table[id].
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        # GPT-2 LEARNS positions (a table with one row per position), unlike the
        # fixed sin/cos of the original Transformer. The table has context_length
        # rows, which is why the model cannot read a window longer than that.
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T) int64 token ids, as produced by the dataloader.
        _, T = ids.shape
        if T > self.context_length:
            raise ValueError(f"sequence length {T} exceeds context_length {self.context_length}")
        tok = self.tok_emb(ids)  # (B, T, D)
        # arange must live on the same device as ids (matters on GPU later).
        pos = self.pos_emb(torch.arange(T, device=ids.device))  # (T, D)
        # (B, T, D) + (T, D): broadcasting adds the same position vectors to every
        # sequence in the batch.
        return self.drop(tok + pos)
