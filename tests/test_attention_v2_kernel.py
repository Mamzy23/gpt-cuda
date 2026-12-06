"""Tests for the CUDA causal attention kernel v2 (online softmax, 64-row x 32-key tiles).
Skipped automatically without a CUDA GPU. They run on Kaggle via kaggle/run_tests.py.

TOLERANCE: atol = rtol = 1e-4, the same as for v0 and v1 and looser than LayerNorm's 1e-5.
  * exp() turns an absolute error e in a score into a relative error of about e in its weight;
  * online softmax rescales the running sum and output by alpha = exp(m_old - m_new) once per
    tile, so at T = 4096 (128 tiles) a rounding error can be multiplied through up to 128
    rescalings, each adding a few ulp, where the exact three-pass softmax adds none;
  * the dot products and the weighted sums are accumulated in a different order from SDPA.
Float32 has about 1e-7 relative precision, so 1e-4 is still about 1000x typical rounding.
"""

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

ATOL = RTOL = 1e-4
# The v0/v1 shapes, then lengths that are not multiples of the row group (64) or the key tile
# (32): T = 1, 7, 33, 100, 1000, 1500, and edges around 32/64.
SHAPES = [(1, 1, 1, 64), (1, 1, 33, 64), (2, 12, 64, 64), (2, 12, 100, 64), (1, 12, 128, 64), (1, 12, 1024, 64),
          (1, 3, 7, 64), (1, 3, 31, 64), (1, 3, 32, 64), (1, 3, 63, 64), (1, 3, 65, 64), (1, 2, 1000, 64),
          (1, 2, 1500, 64)]


@pytest.fixture(scope="module")
def attention_v2():
    from kernels.build import attention_v2 as fn  # compiles on first use

    return fn


def random_qkv(shape, seed=0, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple(torch.randn(*shape, device="cuda", generator=g) * scale for _ in range(3))


def plain_attention(q, k, v):
    """The textbook formula, one tensor op per line (materializes the T x T scores)."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def truth64(q, k, v):
    """Ground truth: the plain formula in float64."""
    return plain_attention(q.double(), k.double(), v.double()).float()


@pytest.mark.parametrize("shape", SHAPES)
def test_matches_sdpa_and_plain_formula(attention_v2, shape):
    q, k, v = random_qkv(shape)
    out = attention_v2(q, k, v)
    assert out.shape == q.shape
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(out, plain_attention(q, k, v), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("T", [2048, 4096])
def test_long_sequences_beyond_the_v1_limit(attention_v2, T):
    # v1 stops at T = 1200; v2 has no shared-memory limit on T. Small B and H keep memory low.
    # Only SDPA here at 4096 (the plain formula would materialize the full score matrix).
    q, k, v = random_qkv((1, 2, T, 64), seed=5)
    out = attention_v2(q, k, v)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL, rtol=RTOL)
    if T <= 2048:
        torch.testing.assert_close(out, plain_attention(q, k, v), atol=ATOL, rtol=RTOL)


def test_agrees_with_v1_up_to_its_limit(attention_v2):
    from kernels.build import attention_v1

    for shape in [(2, 4, 100, 64), (1, 12, 1024, 64), (1, 2, 1200, 64)]:
        q, k, v = random_qkv(shape, seed=3)
        torch.testing.assert_close(attention_v2(q, k, v), attention_v1(q, k, v), atol=ATOL, rtol=RTOL)


def test_first_position_equals_first_value_row(attention_v2):
    # Position 0 attends only to itself: weight exp(0)/exp(0) = 1, so out[0] = v[0].
    q, k, v = random_qkv((2, 3, 17, 64))
    out = attention_v2(q, k, v)
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0], atol=1e-6, rtol=1e-6)


def test_causal_future_keys_and_values_do_not_matter(attention_v2):
    q, k, v = random_qkv((2, 4, 200, 64))
    p = 100  # inside row group 64..127 and inside key tile 96..127: both boundaries mid-way
    out1 = attention_v2(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, p + 1 :] = torch.randn_like(k2[:, :, p + 1 :]) * 10  # wild future keys
    v2[:, :, p + 1 :] = torch.randn_like(v2[:, :, p + 1 :]) * 10  # and values
    out2 = attention_v2(q, k2, v2)
    # Row i only combines keys j <= i, in an order fixed by the code (masked keys have
    # probability exactly 0 and V rows beyond i never reach a row's accumulator with weight
    # != 0), so rows 0..p must be BIT-identical, not merely close.
    assert torch.equal(out1[:, :, : p + 1], out2[:, :, : p + 1])
    assert not torch.equal(out1[:, :, p + 1 :], out2[:, :, p + 1 :])  # the test can actually fail


# ---- tests aimed at the online-softmax rescaling -------------------------------------------


def _rescale_case(first_tile_keys_large: bool):
    """T = 130 (5 key tiles of 32). The query rows are all about (1, ..., 1). Keys are 0 in
    all tiles except one tile, where they are about 12.5 in every dim, so the score q.k/8 is
    about 100 there (and exactly 0 elsewhere). Rows whose first tile holds only tiny scores,
    followed by a tile with scores ~100, force the rescale alpha = exp(0 - 100) ~ 4e-44;
    the reversed placement forces alpha = 1 (the running max does not change later)."""
    g = torch.Generator(device="cuda").manual_seed(11)
    T = 130
    q = torch.ones(1, 1, T, 64, device="cuda") + 0.1 * torch.randn(1, 1, T, 64, device="cuda", generator=g)
    k = torch.zeros(1, 1, T, 64, device="cuda")
    lo = 0 if first_tile_keys_large else 64
    k[:, :, lo : lo + 32] = 12.5 + 0.1 * torch.randn(1, 1, 32, 64, device="cuda", generator=g)
    v = torch.randn(1, 1, T, 64, device="cuda", generator=g)
    assert (q @ k.transpose(-2, -1) / 8).max().item() > 88.8, "setup: scores must exceed the exp overflow point"
    return q, k, v


@pytest.mark.parametrize("first_tile_keys_large", [False, True])
def test_rescale_when_a_later_tile_has_much_larger_scores(attention_v2, first_tile_keys_large):
    q, k, v = _rescale_case(first_tile_keys_large)
    out = attention_v2(q, k, v)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, truth64(q, k, v), atol=ATOL, rtol=RTOL)


def test_large_magnitude_scores_are_stable(attention_v2):
    # Shift every score up by about amp^2/Dh = 98 (largest ~125), above the float32 exp
    # overflow point of ~88.7. Softmax is shift-invariant, so the true answer is ordinary;
    # an implementation that does not subtract the running max would overflow to NaN.
    # (Scaling q and k by a large factor instead would make even float32 PyTorch miss the
    # float64 truth by ~2.5e-4, so that test would measure conditioning, not the kernel.)
    amp = 28.0
    q, k, v = random_qkv((1, 4, 300, 64), seed=1)
    u = torch.full((64,), 1 / 8, device="cuda")  # unit vector
    q, k = q + amp * u, k + amp * u
    assert (q @ k.transpose(-2, -1) / 8.0).max().item() > 88.8
    out = attention_v2(q, k, v)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, truth64(q, k, v), atol=ATOL, rtol=RTOL)


# ---- error cases ----------------------------------------------------------------------------


def test_rejects_other_head_sizes(attention_v2):
    q, k, v = random_qkv((1, 2, 8, 32))
    with pytest.raises(RuntimeError, match="head size"):
        attention_v2(q, k, v)


def test_rejects_non_contiguous_and_wrong_dtype(attention_v2):
    q, k, v = random_qkv((1, 2, 8, 64))
    q_view = q.transpose(1, 2).contiguous().transpose(1, 2)  # same shape and values, permuted strides
    assert q_view.shape == q.shape and not q_view.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        attention_v2(q_view, k, v)
    with pytest.raises(RuntimeError, match="float32"):
        attention_v2(q.half(), k.half(), v.half())


def test_rejects_mismatched_shapes(attention_v2):
    q, k, v = random_qkv((1, 2, 8, 64))
    with pytest.raises(RuntimeError, match="same shape"):
        attention_v2(q, k[:, :, :4].contiguous(), v)


def test_rejects_too_many_heads_for_the_grid(attention_v2):
    # B*H must fit the grid's y dimension (65535). T = 1 keeps the tensors tiny.
    q = torch.zeros(65536, 1, 1, 64, device="cuda")
    with pytest.raises(RuntimeError, match="B\\*H"):
        attention_v2(q, q, q)


def test_empty_input(attention_v2):
    q = torch.empty(0, 2, 8, 64, device="cuda")
    assert attention_v2(q, q, q).shape == q.shape
