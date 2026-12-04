import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model.layers import GELU, FeedForward, LayerNorm

REF_GPT = Path(__file__).parents[1] / "reference/ch04/01_main-chapter-code/gpt.py"
ATOL = 1e-5


def load_reference():
    spec = importlib.util.spec_from_file_location("ref_gpt", REF_GPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- LayerNorm


def random_ln(dim=64, seed=0):
    """A LayerNorm with non-trivial scale/shift so the test exercises them."""
    torch.manual_seed(seed)
    ln = LayerNorm(dim)
    with torch.no_grad():
        ln.scale.copy_(torch.randn(dim))
        ln.shift.copy_(torch.randn(dim))
    return ln


def test_layernorm_shape_preserved():
    x = torch.randn(2, 5, 64)
    assert LayerNorm(64)(x).shape == (2, 5, 64)


def test_layernorm_output_has_zero_mean_unit_variance():
    torch.manual_seed(1)
    x = torch.randn(3, 7, 64) * 10 + 5  # deliberately badly scaled
    out = LayerNorm(64)(x)  # default scale=1, shift=0
    torch.testing.assert_close(out.mean(-1), torch.zeros(3, 7), atol=ATOL, rtol=0)
    # eps shrinks the variance very slightly below 1, hence the looser tolerance.
    torch.testing.assert_close(out.var(-1, unbiased=False), torch.ones(3, 7), atol=1e-3, rtol=0)


def test_layernorm_matches_torch():
    ln = random_ln()
    ref = torch.nn.LayerNorm(64, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(ln.scale)
        ref.bias.copy_(ln.shift)
    x = torch.randn(4, 9, 64) * 3 + 1
    torch.testing.assert_close(ln(x), ref(x), atol=ATOL, rtol=ATOL)


def test_layernorm_matches_reference():
    ln = random_ln()
    ref = load_reference().LayerNorm(64)
    ref.load_state_dict(ln.state_dict())
    x = torch.randn(4, 9, 64) * 3 + 1
    torch.testing.assert_close(ln(x), ref(x), atol=ATOL, rtol=ATOL)


def test_layernorm_matches_brute_force_python():
    """One token, plain Python: mean, variance (divide by D), normalize, scale, shift."""
    ln = random_ln(dim=8, seed=2)
    x = torch.randn(1, 1, 8)
    v = x[0, 0].tolist()
    mean = sum(v) / 8
    var = sum((t - mean) ** 2 for t in v) / 8
    expected = [
        ln.scale[i].item() * (v[i] - mean) / math.sqrt(var + 1e-5) + ln.shift[i].item()
        for i in range(8)
    ]
    torch.testing.assert_close(ln(x)[0, 0], torch.tensor(expected), atol=ATOL, rtol=ATOL)


def test_layernorm_constant_vector_gives_shift_not_nan():
    # variance is 0: only eps saves us from 0/0.
    ln = random_ln(dim=8, seed=3)
    out = ln(torch.full((1, 1, 8), 3.0))
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out[0, 0], ln.shift.detach(), atol=ATOL, rtol=0)


def test_layernorm_tokens_are_independent():
    """Each token is normalized on its own: changing one must not change another."""
    ln = random_ln()
    x = torch.randn(1, 4, 64)
    x2 = x.clone()
    x2[:, 2] = torch.randn(64) * 100
    torch.testing.assert_close(ln(x)[:, [0, 1, 3]], ln(x2)[:, [0, 1, 3]], atol=0, rtol=0)


def test_layernorm_unbiased_variance_would_differ():
    """Guards the unbiased=False choice: using D-1 gives a measurably different result."""
    ln = LayerNorm(8)
    x = torch.randn(1, 1, 8)
    wrong = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True) + 1e-5)
    assert not torch.allclose(ln(x), wrong, atol=1e-3)


# ---------------------------------------------------------------- GELU


def test_gelu_shape_preserved():
    x = torch.randn(2, 5, 64)
    assert GELU()(x).shape == x.shape


def test_gelu_known_values():
    x = torch.tensor([-10.0, 0.0, 10.0])
    out = GELU()(x)
    torch.testing.assert_close(out, torch.tensor([0.0, 0.0, 10.0]), atol=1e-6, rtol=0)


def test_gelu_matches_torch_tanh_version():
    x = torch.linspace(-6, 6, 1001)
    torch.testing.assert_close(
        GELU()(x), F.gelu(x, approximate="tanh"), atol=1e-6, rtol=1e-5
    )


def test_gelu_matches_reference():
    x = torch.linspace(-6, 6, 1001)
    torch.testing.assert_close(GELU()(x), load_reference().GELU()(x), atol=1e-6, rtol=1e-5)


def test_gelu_is_close_to_exact_but_not_identical():
    """The tanh form approximates x*Phi(x). Close (< 1e-3) but a different function,
    which is why we must not swap in the exact erf version for the OpenAI weights."""
    x = torch.linspace(-6, 6, 1001)
    exact = F.gelu(x)  # erf-based
    diff = (GELU()(x) - exact).abs().max()
    assert 1e-5 < diff < 1e-3


def test_gelu_is_not_relu_it_dips_below_zero():
    # Unlike ReLU, GELU has a small negative dip: min is about -0.17 near x = -0.75.
    x = torch.linspace(-3, 3, 6001)
    y = GELU()(x)
    assert -0.18 < y.min() < -0.16
    assert abs(x[y.argmin()].item() + 0.75) < 0.05

# ---------------------------------------------------------------- FeedForward


def test_feedforward_shapes_and_hidden_width():
    ff = FeedForward(64)
    x = torch.randn(2, 5, 64)
    hidden = ff.layers[0](x)
    assert hidden.shape == (2, 5, 256)  # 4 * D
    assert ff(x).shape == (2, 5, 64)


def test_feedforward_matches_manual_matrix_math():
    torch.manual_seed(0)
    ff = FeedForward(16)
    x = torch.randn(2, 3, 16)
    l1, l2 = ff.layers[0], ff.layers[2]
    h = x @ l1.weight.T + l1.bias  # (2, 3, 64)
    h = GELU()(h)
    expected = h @ l2.weight.T + l2.bias  # (2, 3, 16)
    torch.testing.assert_close(ff(x), expected, atol=ATOL, rtol=ATOL)


def test_feedforward_matches_reference():
    torch.manual_seed(1)
    ours = FeedForward(32)
    ref = load_reference().FeedForward({"emb_dim": 32})
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(3, 6, 32)
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=ATOL)


def test_feedforward_acts_on_each_token_independently():
    """No mixing between positions: changing token 2 must leave the others unchanged."""
    torch.manual_seed(2)
    ff = FeedForward(32)
    x = torch.randn(1, 5, 32)
    x2 = x.clone()
    x2[:, 2] = torch.randn(32)
    others = [0, 1, 3, 4]
    torch.testing.assert_close(ff(x)[:, others], ff(x2)[:, others], atol=0, rtol=0)


def test_feedforward_parameter_count_gpt2_small():
    n = sum(p.numel() for p in FeedForward(768).parameters())
    assert n == 768 * 3072 + 3072 + 3072 * 768 + 768 == 4_722_432