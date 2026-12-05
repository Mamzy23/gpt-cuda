"""Tests for the CUDA causal attention kernel v0. Skipped automatically without a CUDA GPU.
They run on Kaggle via kaggle/run_tests.py.

TOLERANCE: atol = rtol = 1e-4, looser than the 1e-5 used for LayerNorm. Reasons:
  * the scores q.k are 64-term dot products summed in a different order than cuBLAS/SDPA,
    and then fed through exp(), which turns an absolute error e in a score into a RELATIVE
    error of about e in the weight (so the errors are amplified, not averaged away);
  * CUDA's expf is not bit-identical to the library implementation (a few ulp);
  * the output is a weighted sum of up to 1024 value vectors, accumulated in another order.
LayerNorm, by contrast, is one pair of reductions over O(1) numbers. Float32 has about 1e-7
relative precision, so 1e-4 is still about 1000x the typical rounding error.
"""

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

ATOL = RTOL = 1e-4
SHAPES = [(1, 1, 1, 64), (1, 1, 33, 64), (2, 12, 64, 64), (2, 12, 100, 64), (1, 12, 128, 64), (1, 12, 1024, 64)]


@pytest.fixture(scope="module")
def attention_v0():
    from kernels.build import attention_v0 as fn  # compiles on first use

    return fn


def random_qkv(shape, seed=0, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple(torch.randn(*shape, device="cuda", generator=g) * scale for _ in range(3))


def plain_attention(q, k, v):
    """The textbook formula, one tensor op per line, same as model/attention.py's core."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, H, T, T)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


@pytest.mark.parametrize("shape", SHAPES)
def test_matches_sdpa_and_plain_formula(attention_v0, shape):
    q, k, v = random_qkv(shape)
    out = attention_v0(q, k, v)
    assert out.shape == q.shape
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(out, plain_attention(q, k, v), atol=ATOL, rtol=RTOL)


def test_first_position_returns_v0(attention_v0):
    # Position 0 can only attend to itself: softmax over one score is 1, so out[0] = v[0].
    q, k, v = random_qkv((2, 3, 17, 64))
    out = attention_v0(q, k, v)
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0], atol=1e-6, rtol=1e-6)


def test_causal_future_keys_and_values_do_not_matter(attention_v0):
    q, k, v = random_qkv((2, 4, 128, 64))
    p = 50
    out1 = attention_v0(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, p + 1 :] = torch.randn_like(k2[:, :, p + 1 :]) * 10  # wild future keys
    v2[:, :, p + 1 :] = torch.randn_like(v2[:, :, p + 1 :]) * 10  # and values
    out2 = attention_v0(q, k2, v2)
    # Row i only reads keys j <= i, with the same fixed order of operations, so rows 0..p
    # must be BIT-identical (torch.equal), not merely close.
    assert torch.equal(out1[:, :, : p + 1], out2[:, :, : p + 1])
    assert not torch.equal(out1[:, :, p + 1 :], out2[:, :, p + 1 :])  # the test can actually fail


def test_large_magnitude_scores_are_stable(attention_v0):
    # q, k ~ N(0, 6^2): scores have std 36, so the largest ones exceed 88, where a naive
    # exp(score) overflows float32 (to inf, then inf/inf = NaN). Max subtraction prevents it.
    q, k, v = random_qkv((1, 4, 256, 64), seed=1, scale=6.0)
    scores = q @ k.transpose(-2, -1) / 8.0
    assert scores.max().item() > 88, "test setup: scores must be large enough to overflow exp"
    out = attention_v0(q, k, v)
    assert torch.isfinite(out).all()
    # The float32 reference suffers the same rounding in the scores, so compare against a
    # float64 computation of the same formula as the ground truth.
    truth = plain_attention(q.double(), k.double(), v.double()).float()
    torch.testing.assert_close(out, truth, atol=ATOL, rtol=RTOL)


def test_rejects_other_head_sizes(attention_v0):
    q, k, v = random_qkv((1, 2, 8, 32))
    with pytest.raises(RuntimeError, match="head size"):
        attention_v0(q, k, v)


def test_rejects_too_long_sequence(attention_v0):
    q = torch.zeros(1, 1, 8193, 64, device="cuda")
    with pytest.raises(RuntimeError, match="too large"):
        attention_v0(q, q, q)


def test_accepts_longest_allowed_sequence(attention_v0):
    q, k, v = random_qkv((1, 1, 8192, 64))
    torch.testing.assert_close(
        attention_v0(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL
    )


def test_rejects_non_contiguous_and_wrong_dtype(attention_v0):
    q, k, v = random_qkv((1, 2, 8, 64))
    q_view = q.transpose(1, 2).contiguous().transpose(1, 2)  # same shape and values, permuted strides
    assert q_view.shape == q.shape and not q_view.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        attention_v0(q_view, k, v)
    with pytest.raises(RuntimeError, match="float32"):
        attention_v0(q.half(), k.half(), v.half())