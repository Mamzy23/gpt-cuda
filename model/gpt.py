"""The full GPT-2 model: embeddings -> N transformer blocks -> LayerNorm -> logits."""

import torch
from torch import nn

from model.block import TransformerBlock
from model.embeddings import GPTEmbeddings
from model.layers import LayerNorm

# GPT-2 "small". drop_rate=0.1 is the training value; use 0.0 (or model.eval())
# for inference. qkv_bias=True because the OpenAI checkpoint has q/k/v biases.
GPT_CONFIG_124M = {
    "vocab_size": 50257,  # GPT-2 BPE vocabulary
    "context_length": 1024,  # longest window the position table covers
    "emb_dim": 768,  # D
    "n_heads": 12,  # head_dim = 768 / 12 = 64
    "n_layers": 12,  # number of transformer blocks
    "drop_rate": 0.1,
    "qkv_bias": True,
}


class GPTModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = GPTEmbeddings(
            cfg["vocab_size"], cfg["context_length"], cfg["emb_dim"], cfg["drop_rate"]
        )
        self.trf_blocks = nn.Sequential(
            *[
                TransformerBlock(cfg["emb_dim"], cfg["n_heads"], cfg["drop_rate"], cfg["qkv_bias"])
                for _ in range(cfg["n_layers"])
            ]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # Output head: D -> vocab logits. No bias, as in GPT-2.
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        # Weight tying: the head reuses the token-embedding table (one shared
        # (vocab, D) tensor). Embedding maps token -> vector; the head maps vector ->
        # score per token, and "similar to token t's embedding" is a natural score.
        # The OpenAI checkpoint is trained this way, and it saves 38.6M parameters:
        # 124.4M instead of 163.0M.
        self.out_head.weight = self.emb.tok_emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T) int64 -> logits: (B, T, vocab_size)
        x = self.emb(ids)  # (B, T, D)
        x = self.trf_blocks(x)  # (B, T, D)
        x = self.final_norm(x)  # (B, T, D)  (needed: pre-LN blocks leave x un-normalized)
        # logits[b, t] scores every vocab token as the NEXT token after position t.
        return self.out_head(x)  # (B, T, vocab)
