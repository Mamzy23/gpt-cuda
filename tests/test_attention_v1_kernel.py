"""Tests for the CUDA causal attention kernel v1 (tiled, Br=8 rows per block, Bc=32 keys per tile). Skipped automatically without a CUDA GPU.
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
# The first six are the v0 shapes. The rest are not multiples of the row-group size (8) or the
# tile size (32): T = 1, 33, 100, 1000 plus 7/8/9 and 31/32/33/65 around the block and tile edges.
SHAPES = [(1, 1, 1, 64), (1, 1, 33, 64), (2, 12, 64, 64), (2, 12, 100, 64), (1, 12, 128, 64), (1, 12, 1024, 64),
          (1, 2, 1000, 64), (1, 3, 7, 64), (1, 3, 8, 64), (1, 3, 9, 64), (1, 3, 31, 64), (1, 3, 32, 64), (1, 3, 65, 64)]


@pytest.fixture(scope="module")
def attention_v1():
    from kernels.build import attention_v1 as fn  # compiles on first use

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
def test_matches_sdpa_and_plain_formula(attention_v1, shape):
    q, k, v = random_qkv(shape)
    out = attention_v1(q, k, v)
    assert out.shape == q.shape
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(out, plain_attention(q, k, v), atol=ATOL, rtol=RTOL)


def test_agrees_with_v0(attention_v1):
    # Same math, different tiling and summation order: equal up to rounding.
    from kernels.build import attention_v0

    for shape in [(2, 4, 100, 64), (1, 12, 1024, 64)]:
        q, k, v = random_qkv(shape, seed=3)
        torch.testing.assert_close(attention_v1(q, k, v), attention_v0(q, k, v), atol=ATOL, rtol=RTOL)


def test_first_position_equals_first_value_row(attention_v1):
    # Position 0 can only attend to itself: softmax over one score is 1, so out[0] = v[0].
    q, k, v = random_qkv((2, 3, 17, 64))
    out = attention_v1(q, k, v)
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0], atol=1e-6, rtol=1e-6)


def test_causal_future_keys_and_values_do_not_matter(attention_v1):
    q, k, v = random_qkv((2, 4, 128, 64))
    p = 50  # inside row group 48..55 and inside key tile 32..63: both boundaries are mid-way
    out1 = attention_v1(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, p + 1 :] = torch.randn_like(k2[:, :, p + 1 :]) * 10  # wild future keys
    v2[:, :, p + 1 :] = torch.randn_like(v2[:, :, p + 1 :]) * 10  # and values
    out2 = attention_v1(q, k2, v2)
    # Row i only reads keys j <= i, with the same fixed order of operations, so rows 0..p
    # must be BIT-identical (torch.equal), not merely close.
    assert torch.equal(out1[:, :, : p + 1], out2[:, :, : p + 1])
    assert not torch.equal(out1[:, :, p + 1 :], out2[:, :, p + 1 :])  # the test can actually fail


def test_large_magnitude_scores_are_stable(attention_v1):
    # Add a large constant direction to q and k, so every score is shifted up by about
    # amp^2/Dh = 98 and the largest reach ~125. exp(score) overflows float32 above ~88.7
    # (inf, then inf/inf = NaN), so an implementation WITHOUT max subtraction fails here.
    # Softmax is shift-invariant, so the true answer is still an ordinary attention result.
    # (Scaling q, k by a big factor instead would make even PyTorch's float32 result miss
    # the float64 truth by 2.5e-4, so the test would measure conditioning, not the kernel.)
    amp = 28.0
    q, k, v = random_qkv((1, 4, 256, 64), seed=1)
    u = torch.full((64,), 1 / 8, device="cuda")  # unit vector
    q, k = q + amp * u, k + amp * u
    scores = q @ k.transpose(-2, -1) / 8.0
    assert scores.max().item() > 88.8, "test setup: scores must be large enough to overflow exp"
    out = attention_v1(q, k, v)
    assert torch.isfinite(out).all()
    # Ground truth: the same formula in float64. (On CPU this input gives a float32 error of
    # about 3e-5, so 1e-4 is a fair bound.)
    truth = plain_attention(q.double(), k.double(), v.double()).float()
    torch.testing.assert_close(out, truth, atol=ATOL, rtol=RTOL)

def test_rejects_other_head_sizes(attention_v1):
    q, k, v = random_qkv((1, 2, 8, 32))
    with pytest.raises(RuntimeError, match="head size"):
        attention_v1(q, k, v)


def test_rejects_too_long_sequence(attention_v1):
    q = torch.zeros(1, 1, 1201, 64, device="cuda")
    with pytest.raises(RuntimeError, match="too large"):
        attention_v1(q, q, q)


def test_accepts_longest_allowed_sequence(attention_v1):
    q, k, v = random_qkv((1, 1, 1200, 64))  # MAX_T: 8 score rows + tile + q fill ~48.7 KB of shared memory
    torch.testing.assert_close(
        attention_v1(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL
    )


def test_rejects_non_contiguous_and_wrong_dtype(attention_v1):
    q, k, v = random_qkv((1, 2, 8, 64))
    q_view = q.transpose(1, 2).contiguous().transpose(1, 2)  # same shape and values, permuted strides
    assert q_view.shape == q.shape and not q_view.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        attention_v1(q_view, k, v)
    with pytest.raises(RuntimeError, match="float32"):
        attention_v1(q.half(), k.half(), v.half())