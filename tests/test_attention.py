import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model.attention import SelfAttention

REF_GPT = Path(__file__).parents[1] / "reference/ch04/01_main-chapter-code/gpt.py"
ATOL = 1e-5  # float32 matmul/softmax reorderings differ by ~1e-7; 1e-5 is generous.


def load_reference():
    spec = importlib.util.spec_from_file_location("ref_gpt", REF_GPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- (a) single head


def test_self_attention_shapes():
    torch.manual_seed(0)
    attn = SelfAttention(d_in=16, d_out=8)
    x = torch.randn(2, 5, 16)
    out, w = attn(x, return_weights=True)
    assert out.shape == (2, 5, 8)
    assert w.shape == (2, 5, 5)


def test_weights_are_distributions():
    torch.manual_seed(0)
    _, w = SelfAttention(16, 8)(torch.randn(2, 5, 16), return_weights=True)
    assert (w >= 0).all()
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 5), atol=ATOL, rtol=0)


def test_matches_brute_force_loops():
    """Independent check: the same math with plain Python loops over i and j."""
    torch.manual_seed(1)
    attn = SelfAttention(6, 4, qkv_bias=True)
    x = torch.randn(1, 4, 6)
    q, k, v = (f(x)[0].detach() for f in (attn.W_query, attn.W_key, attn.W_value))
    expected = torch.zeros(4, 4)
    for i in range(4):
        s = [float(q[i] @ k[j]) / math.sqrt(4) for j in range(4)]
        m = max(s)
        e = [math.exp(t - m) for t in s]
        p = [t / sum(e) for t in e]
        for j in range(4):
            expected[i] += p[j] * v[j]
    torch.testing.assert_close(attn(x)[0], expected, atol=ATOL, rtol=ATOL)


def test_matches_torch_sdpa():
    torch.manual_seed(2)
    attn = SelfAttention(16, 8, qkv_bias=True)
    x = torch.randn(3, 7, 16)
    expected = F.scaled_dot_product_attention(attn.W_query(x), attn.W_key(x), attn.W_value(x))
    torch.testing.assert_close(attn(x), expected, atol=ATOL, rtol=ATOL)


def test_matches_reference_one_head_without_mask():
    """Reference MultiHeadAttention with 1 head. It always masks and always has an
    output projection, so neutralize both: zero its mask, make out_proj the identity."""
    torch.manual_seed(3)
    ref = load_reference().MultiHeadAttention(
        d_in=16, d_out=8, context_length=10, dropout=0.0, num_heads=1, qkv_bias=True
    ).eval()
    ref.mask.zero_()  # nothing is masked
    with torch.no_grad():
        ref.out_proj.weight.copy_(torch.eye(8))
        ref.out_proj.bias.zero_()
    ours = SelfAttention(16, 8, qkv_bias=True).eval()
    for name in ("W_query", "W_key", "W_value"):
        getattr(ours, name).load_state_dict(getattr(ref, name).state_dict())
    x = torch.randn(3, 7, 16)
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=ATOL)


def test_without_mask_or_positions_attention_ignores_order():
    """Permuting the tokens just permutes the outputs: attention alone has no sense
    of order. This is why step 2 adds position embeddings."""
    torch.manual_seed(4)
    attn = SelfAttention(16, 8)
    x = torch.randn(1, 6, 16)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    torch.testing.assert_close(attn(x[:, perm]), attn(x)[:, perm], atol=ATOL, rtol=ATOL)


# ---------------------------------------------------------------- (b) causal mask


def test_causal_weights_are_lower_triangular():
    torch.manual_seed(5)
    _, w = SelfAttention(16, 8, causal=True)(torch.randn(2, 6, 16), return_weights=True)
    assert (w.triu(diagonal=1) == 0).all()  # exactly zero, not just small
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 6), atol=ATOL, rtol=0)
    assert not torch.isnan(w).any()


def test_first_token_attends_only_to_itself():
    torch.manual_seed(6)
    _, w = SelfAttention(16, 8, causal=True)(torch.randn(2, 6, 16), return_weights=True)
    torch.testing.assert_close(w[:, 0, 0], torch.ones(2), atol=ATOL, rtol=0)


def test_output_does_not_depend_on_future_tokens():
    """Change tokens after position t: outputs up to t must not change at all."""
    torch.manual_seed(7)
    attn = SelfAttention(16, 8, causal=True)
    x = torch.randn(1, 8, 16)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 16)
    torch.testing.assert_close(attn(x)[:, :5], attn(x2)[:, :5], atol=ATOL, rtol=0)
    assert not torch.allclose(attn(x)[:, 5:], attn(x2)[:, 5:])  # but later ones do change


def test_causal_matches_torch_sdpa():
    torch.manual_seed(8)
    attn = SelfAttention(16, 8, qkv_bias=True, causal=True)
    x = torch.randn(3, 7, 16)
    expected = F.scaled_dot_product_attention(
        attn.W_query(x), attn.W_key(x), attn.W_value(x), is_causal=True
    )
    torch.testing.assert_close(attn(x), expected, atol=ATOL, rtol=ATOL)


def test_causal_matches_reference_one_head():
    """Reference keeps its own causal mask here; only out_proj is made the identity."""
    torch.manual_seed(9)
    ref = load_reference().MultiHeadAttention(
        d_in=16, d_out=8, context_length=10, dropout=0.0, num_heads=1, qkv_bias=True
    ).eval()
    with torch.no_grad():
        ref.out_proj.weight.copy_(torch.eye(8))
        ref.out_proj.bias.zero_()
    ours = SelfAttention(16, 8, qkv_bias=True, causal=True).eval()
    for name in ("W_query", "W_key", "W_value"):
        getattr(ours, name).load_state_dict(getattr(ref, name).state_dict())
    x = torch.randn(3, 7, 16)  # T=7 < context_length=10: reference slices its mask
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=ATOL)


def test_causal_matches_brute_force_row():
    """Row i of the weights = softmax over only the first i+1 scores, by hand."""
    torch.manual_seed(10)
    attn = SelfAttention(6, 4, causal=True)
    x = torch.randn(1, 5, 6)
    _, w = attn(x, return_weights=True)
    q, k = attn.W_query(x)[0].detach(), attn.W_key(x)[0].detach()
    for i in range(5):
        s = (q[i] @ k[: i + 1].T) / 2.0  # only tokens 0..i
        torch.testing.assert_close(w[0, i, : i + 1], torch.softmax(s, 0), atol=ATOL, rtol=ATOL)