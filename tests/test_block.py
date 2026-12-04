import importlib.util
from pathlib import Path

import torch

from model.block import TransformerBlock

REF_GPT = Path(__file__).parents[1] / "reference/ch04/01_main-chapter-code/gpt.py"
ATOL = 1e-5


def load_reference():
    spec = importlib.util.spec_from_file_location("ref_gpt", REF_GPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_block(dim=32, heads=4, drop=0.0, bias=True, seed=0):
    torch.manual_seed(seed)
    return TransformerBlock(dim, heads, drop, bias).eval()


def test_block_preserves_shape():
    x = torch.randn(2, 6, 32)
    assert make_block()(x).shape == x.shape


def test_block_matches_reference():
    torch.manual_seed(1)
    cfg = dict(emb_dim=32, n_heads=4, context_length=16, drop_rate=0.0, qkv_bias=True)
    ref = load_reference().TransformerBlock(cfg).eval()
    ours = make_block()
    result = ours.load_state_dict(ref.state_dict(), strict=False)
    # The only thing the reference has that we don't is its stored causal mask.
    assert result.missing_keys == []
    assert result.unexpected_keys == ["att.mask"]
    x = torch.randn(3, 7, 32)  # T=7 < context_length=16
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=ATOL)


def test_block_is_pre_layernorm_residual_composition():
    """Independent check: rebuild the block from its parts, written out by hand."""
    b = make_block(seed=2)
    x = torch.randn(2, 5, 32)
    h = x + b.att(b.norm1(x))  # attention branch
    expected = h + b.ff(b.norm2(h))  # feed-forward branch
    torch.testing.assert_close(b(x), expected, atol=ATOL, rtol=ATOL)


def test_block_is_identity_when_both_branches_output_zero():
    """The residual path: zero the last layer of each branch and the block must pass x through."""
    b = make_block(seed=3)
    with torch.no_grad():
        for lin in (b.att.out_proj, b.ff.layers[2]):
            lin.weight.zero_()
            lin.bias.zero_()
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(b(x), x, atol=0, rtol=0)


def test_block_is_still_causal():
    b = make_block(seed=4)
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 32)
    torch.testing.assert_close(b(x)[:, :5], b(x2)[:, :5], atol=ATOL, rtol=0)


def test_block_eval_is_deterministic_with_dropout_configured():
    b = make_block(drop=0.5, seed=5)
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(b(x), b(x), atol=0, rtol=0)


def test_block_parameter_count_gpt2_small():
    b = TransformerBlock(768, 12, 0.0, True)
    parts = {
        "norm1": 2 * 768,
        "attention": 4 * 768 * 768 + 3 * 768 + 768,  # q,k,v,out weights + q,k,v,out biases
        "norm2": 2 * 768,
        "feed_forward": 4_722_432,
    }
    assert sum(p.numel() for p in b.att.parameters()) == parts["attention"] == 2_362_368
    assert sum(p.numel() for p in b.parameters()) == sum(parts.values()) == 7_087_872
