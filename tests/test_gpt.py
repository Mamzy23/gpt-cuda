import importlib.util
from pathlib import Path

import pytest
import torch

from model.dataloader import create_dataloader
from model.gpt import GPT_CONFIG_124M, GPTModel

ROOT = Path(__file__).parents[1]
REF_GPT = ROOT / "reference/ch04/01_main-chapter-code/gpt.py"
VERDICT = ROOT / "reference/ch02/01_main-chapter-code/the-verdict.txt"
ATOL = 1e-4  # whole-network float32 comparison; 12-layer sums reorder slightly

# Small config so most tests run in a fraction of a second.
SMALL = dict(vocab_size=300, context_length=32, emb_dim=64, n_heads=4, n_layers=3,
             drop_rate=0.0, qkv_bias=True)


def load_reference():
    spec = importlib.util.spec_from_file_location("ref_gpt", REF_GPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_pair(cfg=SMALL, seed=0):
    """Our model and a reference model with identical weights."""
    torch.manual_seed(seed)
    ref = load_reference().GPTModel(cfg).eval()
    ours = GPTModel(cfg).eval()
    ours.emb.tok_emb.load_state_dict(ref.tok_emb.state_dict())
    ours.emb.pos_emb.load_state_dict(ref.pos_emb.state_dict())
    r = ours.trf_blocks.load_state_dict(ref.trf_blocks.state_dict(), strict=False)
    assert r.missing_keys == [] and all(k.endswith("att.mask") for k in r.unexpected_keys)
    ours.final_norm.load_state_dict(ref.final_norm.state_dict())
    # The reference's head is a separate, randomly initialised matrix. Tie it to the
    # embedding, exactly as the OpenAI weights (and our model) do.
    with torch.no_grad():
        ref.out_head.weight.copy_(ref.tok_emb.weight)
    return ours, ref


def test_logits_shape_small():
    model = GPTModel(SMALL).eval()
    ids = torch.randint(0, 300, (3, 10))
    assert model(ids).shape == (3, 10, 300)


def test_logits_match_reference():
    ours, ref = make_pair()
    ids = torch.randint(0, 300, (3, 12))
    torch.testing.assert_close(ours(ids), ref(ids), atol=ATOL, rtol=1e-4)


def test_logits_match_reference_at_full_context_length():
    ours, ref = make_pair(seed=1)
    ids = torch.randint(0, 300, (2, SMALL["context_length"]))
    torch.testing.assert_close(ours(ids), ref(ids), atol=ATOL, rtol=1e-4)


def test_output_head_is_tied_to_token_embedding():
    m = GPTModel(SMALL)
    assert m.out_head.weight is m.emb.tok_emb.weight


def test_logits_do_not_depend_on_future_tokens():
    torch.manual_seed(2)
    model = GPTModel(SMALL).eval()
    ids = torch.randint(0, 300, (1, 10))
    ids2 = ids.clone()
    ids2[:, 6:] = torch.randint(0, 300, (1, 4))
    torch.testing.assert_close(model(ids)[:, :6], model(ids2)[:, :6], atol=1e-5, rtol=0)


def test_eval_is_deterministic_train_is_not():
    cfg = {**SMALL, "drop_rate": 0.3}
    model = GPTModel(cfg)
    ids = torch.randint(0, 300, (2, 8))
    model.eval()
    torch.testing.assert_close(model(ids), model(ids), atol=0, rtol=0)
    model.train()
    assert not torch.allclose(model(ids), model(ids))


def test_too_long_input_is_rejected():
    model = GPTModel(SMALL).eval()
    with pytest.raises(ValueError, match="context_length"):
        model(torch.zeros(1, 33, dtype=torch.long))


def test_dataloader_batch_goes_through_the_model():
    """Real pipeline: text -> BPE ids -> dataloader batch (B, T) -> model -> logits."""
    text = VERDICT.read_text(encoding="utf-8")
    x, _y = next(iter(create_dataloader(text, batch_size=2, max_length=4, stride=4, shuffle=False)))
    cfg = {**GPT_CONFIG_124M, "n_layers": 2, "drop_rate": 0.0}  # real vocab, fewer layers: fast
    logits = GPTModel(cfg).eval()(x)
    assert x.shape == (2, 4)
    assert logits.shape == (2, 4, 50257)


# ---------------------------------------------------------------- full GPT-2 small


def test_parameter_count_matches_gpt2_small():
    """GPT-2 small has 124,439,808 parameters (with the output head tied to the embedding)."""
    model = GPTModel(GPT_CONFIG_124M)
    total = sum(p.numel() for p in model.parameters())  # parameters() counts a shared tensor once

    # Rebuild the number from the architecture, independently of the code under test.
    d, v, ctx, n = 768, 50257, 1024, 12
    embeddings = v * d + ctx * d  # token table + position table
    per_block = (
        2 * d  # LayerNorm 1
        + 3 * (d * d + d) + (d * d + d)  # q, k, v and output projections, each with bias
        + 2 * d  # LayerNorm 2
        + (d * 4 * d + 4 * d) + (4 * d * d + d)  # feed-forward
    )
    expected = embeddings + n * per_block + 2 * d  # + final LayerNorm
    assert per_block == 7_087_872
    assert total == expected == 124_439_808
    # Untied, the head would add a second (vocab, D) matrix:
    assert total + v * d == 163_037_184


def test_full_size_forward_shape():
    cfg = {**GPT_CONFIG_124M, "drop_rate": 0.0}
    model = GPTModel(cfg).eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 50257, (1, 16)))
    assert logits.shape == (1, 16, 50257)
    assert torch.isfinite(logits).all()
