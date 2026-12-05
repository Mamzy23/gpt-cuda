"""Tests for the CUDA LayerNorm kernel v1 (warp-shuffle reductions). Skipped automatically without a CUDA GPU
(e.g. on the CPU-only laptop). They run on Kaggle via kaggle/run_tests.py.

Tolerance: float32, atol = rtol = 1e-5 against both references. The kernel adds the
numbers in a different order than PyTorch, so results differ in the last bits, but the
normalized values are O(1), so 1e-5 is about 100x the expected rounding error.
"""

import pytest
import torch
import torch.nn.functional as F

from model.layers import LayerNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

ATOL = RTOL = 1e-5


@pytest.fixture(scope="module")
def layernorm_v1():
    from kernels.build import layernorm_v1 as fn  # compiles on first use

    return fn


def random_inputs(shape, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(*shape, device="cuda", generator=g) * 3 + 5  # non-zero mean, non-unit spread
    D = shape[-1]
    scale = torch.randn(D, device="cuda", generator=g)
    shift = torch.randn(D, device="cuda", generator=g)
    return x, scale, shift


# D=768 is GPT-2. The others straddle the warp size (31/32/33) and the block size (255/257),
# so some threads and some whole warps get no elements, plus tiny and larger-than-block cases.
@pytest.mark.parametrize("shape", [(1, 768), (4, 1024, 768), (3, 5, 100), (7, 1), (2, 31), (2, 32), (2, 33), (2, 255), (2, 257), (5, 1024), (5, 5000)])
def test_matches_F_layer_norm(layernorm_v1, shape):
    x, scale, shift = random_inputs(shape)
    expected = F.layer_norm(x, (shape[-1],), scale, shift, 1e-5)
    out = layernorm_v1(x, scale, shift, 1e-5)
    assert out.shape == x.shape
    torch.testing.assert_close(out, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("shape", [(1, 768), (4, 64, 768), (3, 5, 100)])
def test_matches_our_model_layernorm(layernorm_v1, shape):
    x, scale, shift = random_inputs(shape)
    ours = LayerNorm(shape[-1]).cuda()
    with torch.no_grad():
        ours.scale.copy_(scale)
        ours.shift.copy_(shift)
        expected = ours(x)
    out = layernorm_v1(x, scale, shift, ours.eps)
    torch.testing.assert_close(out, expected, atol=ATOL, rtol=RTOL)


def test_default_init_gives_zero_mean_unit_variance(layernorm_v1):
    x, _, _ = random_inputs((16, 768))
    out = layernorm_v1(x, torch.ones(768, device="cuda"), torch.zeros(768, device="cuda"))
    assert out.mean(dim=-1).abs().max().item() < 1e-5
    assert (out.var(dim=-1, unbiased=False) - 1).abs().max().item() < 1e-3  # eps shrinks it slightly


def test_non_contiguous_input(layernorm_v1):
    x, _, _ = random_inputs((768, 8))
    _, scale, shift = random_inputs((8, 768))
    xt = x.t()  # (8, 768) view with swapped strides: not contiguous
    assert not xt.is_contiguous()
    torch.testing.assert_close(
        layernorm_v1(xt, scale, shift), F.layer_norm(xt, (768,), scale, shift, 1e-5), atol=ATOL, rtol=RTOL
    )


def test_constant_row_gives_shift(layernorm_v1):
    # variance 0: the output must be exactly `shift` (eps prevents 0/0), not NaN
    x = torch.full((2, 768), 3.0, device="cuda")
    scale, shift = torch.ones(768, device="cuda"), torch.full((768,), 0.5, device="cuda")
    out = layernorm_v1(x, scale, shift)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, shift.expand(2, 768), atol=ATOL, rtol=RTOL)


def test_v1_matches_v0(layernorm_v1):
    # v1 changes only the reduction, so it must agree with v0 up to summation-order rounding.
    from kernels.build import layernorm_v0

    x, scale, shift = random_inputs((64, 768))
    torch.testing.assert_close(layernorm_v1(x, scale, shift), layernorm_v0(x, scale, shift), atol=ATOL, rtol=RTOL)


def test_rejects_wrong_dtype(layernorm_v1):
    x = torch.randn(2, 8, device="cuda", dtype=torch.float16)
    p = torch.ones(8, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        layernorm_v1(x, p, p)


def test_empty_batch(layernorm_v1):
    x = torch.empty(0, 768, device="cuda")
    out = layernorm_v1(x, torch.ones(768, device="cuda"), torch.zeros(768, device="cuda"))
    assert out.shape == (0, 768)
