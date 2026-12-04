"""Text generation: repeatedly predict the next token and append it.

The model outputs, for every position, scores (logits) for the NEXT token. To
generate, we run the model on the text so far, look only at the last position's
scores, pick one token, append it, and repeat. There is no KV cache (each step
re-runs the whole window): simple and obviously correct, and it makes every step the
same full forward pass, which is what we want to profile later.
"""

import torch

from model.tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """ids: (B, T) int64 prompt. Returns (B, T + n) with n <= max_new_tokens.

    temperature == 0 -> greedy (always the most likely token, fully deterministic).
    temperature > 0  -> sample from softmax(logits / temperature); higher = more random.
    top_k            -> before sampling keep only the k highest-scoring tokens.
    eos_id           -> stop early when every sequence in the batch has produced it.
    generator        -> a seeded torch.Generator, for reproducible sampling.
    """
    model.eval()  # dropout off
    context_length = model.cfg["context_length"]
    done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)

    for _ in range(max_new_tokens):
        # The position table only has context_length rows: keep the last ones.
        window = ids[:, -context_length:]  # (B, <=ctx)
        logits = model(window)[:, -1, :]  # (B, vocab): scores for the next token only

        if top_k is not None:
            # k-th largest score per row; everything below it can never be chosen.
            kth = torch.topk(logits, top_k).values[:, -1:]  # (B, 1)
            logits = logits.masked_fill(logits < kth, float("-inf"))

        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)  # (B, vocab)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
        else:
            next_id = logits.argmax(dim=-1, keepdim=True)  # (B, 1)

        if eos_id is not None:
            # Sequences that already finished keep emitting eos instead of new text.
            next_id = torch.where(done[:, None], torch.full_like(next_id, eos_id), next_id)
            done |= next_id[:, 0] == eos_id
        ids = torch.cat([ids, next_id], dim=1)  # (B, T+1)
        if eos_id is not None and done.all():
            break
    return ids


def generate_text(
    model: torch.nn.Module, prompt: str, max_new_tokens: int = 50, **kwargs
) -> str:
    """Convenience wrapper: str -> ids -> generate -> str (prompt included)."""
    tok = Tokenizer()
    ids = torch.tensor([tok.encode(prompt)])  # (1, T)
    out = generate(model, ids, max_new_tokens, eos_id=tok.eot_id, **kwargs)
    return tok.decode(out[0].tolist())
