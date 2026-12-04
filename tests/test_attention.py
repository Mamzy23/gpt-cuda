import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model.attention import MultiHeadAttention, SelfAttention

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

# ---------------------------------------------------------------- (c) multi-head


def make_mha(d_in=32, d_out=32, heads=4, qkv_bias=True, dropout=0.0):
    torch.manual_seed(11)
    return MultiHeadAttention(d_in, d_out, heads, dropout=dropout, qkv_bias=qkv_bias).eval()


def test_mha_shapes_at_gpt2_size():
    torch.manual_seed(0)
    mha = MultiHeadAttention(768, 768, num_heads=12).eval()
    assert mha.head_dim == 64
    x = torch.randn(2, 10, 768)
    out, w = mha(x, return_weights=True)
    assert out.shape == (2, 10, 768)
    assert w.shape == (2, 12, 10, 10)


def test_mha_rejects_indivisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(32, 30, num_heads=4)


@pytest.mark.parametrize("T", [1, 7, 16])  # 16 == context_length of the reference below
def test_mha_matches_reference(T):
    torch.manual_seed(12)
    ref = load_reference().MultiHeadAttention(
        d_in=32, d_out=32, context_length=16, dropout=0.0, num_heads=4, qkv_bias=True
    ).eval()
    ours = make_mha()
    ours.load_state_dict(ref.state_dict(), strict=False)  # reference also stores a mask buffer
    x = torch.randn(3, T, 32)
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=ATOL)


def test_mha_matches_torch_sdpa():
    mha = make_mha()
    x = torch.randn(2, 9, 32)
    q, k, v = (mha._split_heads(f(x)) for f in (mha.W_query, mha.W_key, mha.W_value))
    ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, hd)
    expected = mha.out_proj(ctx.transpose(1, 2).reshape(2, 9, 32))
    torch.testing.assert_close(mha(x), expected, atol=ATOL, rtol=ATOL)


def test_each_head_equals_a_single_head_on_its_slice():
    """Independent check of the head split: head h must equal a standalone causal
    SelfAttention that uses rows h*hd:(h+1)*hd of the three projection matrices."""
    mha = make_mha()
    x = torch.randn(2, 6, 32)
    hd = mha.head_dim
    _, w = mha(x, return_weights=True)
    head_outputs = []
    for h in range(mha.num_heads):
        sl = slice(h * hd, (h + 1) * hd)
        single = SelfAttention(32, hd, qkv_bias=True, causal=True)
        with torch.no_grad():
            for name in ("W_query", "W_key", "W_value"):
                lin = getattr(mha, name)
                getattr(single, name).weight.copy_(lin.weight[sl])
                getattr(single, name).bias.copy_(lin.bias[sl])
        out_h, w_h = single(x, return_weights=True)
        torch.testing.assert_close(w[:, h], w_h, atol=ATOL, rtol=ATOL)
        head_outputs.append(out_h)
    expected = mha.out_proj(torch.cat(head_outputs, dim=-1))  # concat heads, then mix
    torch.testing.assert_close(mha(x), expected, atol=ATOL, rtol=ATOL)


def test_mha_weights_causal_and_normalized():
    _, w = make_mha()(torch.randn(2, 6, 32), return_weights=True)
    assert (w.triu(diagonal=1) == 0).all()
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 4, 6), atol=ATOL, rtol=0)


def test_mha_output_does_not_depend_on_future_tokens():
    mha = make_mha()
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 32)
    torch.testing.assert_close(mha(x)[:, :5], mha(x2)[:, :5], atol=ATOL, rtol=0)


def test_mha_dropout_only_in_train_mode():
    mha = make_mha(dropout=0.5)
    x = torch.randn(2, 6, 32)
    torch.testing.assert_close(mha(x), mha(x), rtol=0, atol=0)  # eval: deterministic
    mha.train()
    torch.manual_seed(0)
    _, w = mha(x, return_weights=True)
    masked_cells = 2 * 4 * 15  # B * H * (cells above the diagonal of a 6x6)
    assert (w == 0).sum() > masked_cells  # dropout zeroed visible weights as well