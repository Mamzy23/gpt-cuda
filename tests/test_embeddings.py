import importlib.util
from pathlib import Path

import pytest
import torch

from model.dataloader import create_dataloader
from model.embeddings import GPTEmbeddings

ROOT = Path(__file__).parents[1]
VERDICT = ROOT / "reference/ch02/01_main-chapter-code/the-verdict.txt"
REF_GPT = ROOT / "reference/ch04/01_main-chapter-code/gpt.py"

# GPT-2 124M sizes.
VOCAB, CTX, DIM = 50257, 1024, 768
B, T = 8, 4


@pytest.fixture(scope="module")
def batch():
    """A real batch of token ids from our own dataloader: (B, T) int64."""
    text = VERDICT.read_text(encoding="utf-8")
    loader = create_dataloader(text, batch_size=B, max_length=T, stride=T, shuffle=False)
    x, _y = next(iter(loader))
    return x


@pytest.fixture(scope="module")
def emb():
    torch.manual_seed(0)
    return GPTEmbeddings(VOCAB, CTX, DIM, drop_rate=0.0).eval()


def test_shapes_at_each_stage(batch, emb):
    assert batch.shape == (B, T) and batch.dtype == torch.long
    assert emb.tok_emb(batch).shape == (B, T, DIM)
    assert emb.pos_emb(torch.arange(T)).shape == (T, DIM)
    assert emb(batch).shape == (B, T, DIM)


def test_matches_manual_table_lookup(batch, emb):
    # Independent computation: index the weight tables directly.
    expected = emb.tok_emb.weight[batch] + emb.pos_emb.weight[:T]
    torch.testing.assert_close(emb(batch), expected, rtol=0, atol=0)


def test_position_matters(emb):
    # Same token id at every position must still give different vectors.
    ids = torch.full((1, T), 464)
    out = emb(ids)[0]
    assert not torch.allclose(out[0], out[1])


def test_same_token_same_position_is_batch_independent(emb):
    ids = torch.tensor([[1, 2, 3], [1, 9, 9]])
    out = emb(ids)
    torch.testing.assert_close(out[0, 0], out[1, 0], rtol=0, atol=0)


def test_too_long_sequence_raises(emb):
    with pytest.raises(ValueError, match="exceeds context_length"):
        emb(torch.zeros(1, CTX + 1, dtype=torch.long))


def test_dropout_only_in_train_mode(batch):
    e = GPTEmbeddings(VOCAB, CTX, DIM, drop_rate=0.5)
    e.eval()
    torch.testing.assert_close(e(batch), e(batch), rtol=0, atol=0)
    e.train()
    assert (e(batch) == 0).any()  # some entries zeroed


def test_matches_reference_gpt_embeddings(batch, emb):
    """Same weights in the reference GPTModel -> same embedding output."""
    spec = importlib.util.spec_from_file_location("ref_gpt", REF_GPT)
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)
    cfg = dict(vocab_size=VOCAB, context_length=CTX, emb_dim=DIM, n_heads=12,
               n_layers=1, drop_rate=0.0, qkv_bias=False)
    ref = ref_mod.GPTModel(cfg).eval()
    ref.tok_emb.load_state_dict(emb.tok_emb.state_dict())
    ref.pos_emb.load_state_dict(emb.pos_emb.state_dict())
    # The reference does this inline in GPTModel.forward (lines "tok_embeds ... drop_emb").
    expected = ref.drop_emb(ref.tok_emb(batch) + ref.pos_emb(torch.arange(T)))
    torch.testing.assert_close(emb(batch), expected, rtol=0, atol=0)
