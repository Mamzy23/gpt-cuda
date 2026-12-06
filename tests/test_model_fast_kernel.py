"""Tests for model/fast.py: the CUDA kernels wired into GPTModel (step 9).

The file name matches tests/test_*_kernel.py, so kaggle/run_tests.py runs it. It has two
kinds of tests:
  * CPU-capable tests (conversion bookkeeping, fallbacks, the error checks): run everywhere.
  * GPU tests: skipped without CUDA.
On Kaggle NOTHING may be skipped, including the real-weights test: the runner downloads the
pinned, checksum-verified weights first and fails loudly if that does not work.

LOGITS TOLERANCE (GPU tests): atol = rtol = 1e-3. Chosen in advance, not tuned. Each kernel
matches its PyTorch version to about 1e-6 to 1e-5 (see the kernel tests), and these small
differences pass through 12 blocks of residual additions; logits of the randomly initialized
model are O(1) to O(10), so 1e-3 leaves two to three orders of magnitude of headroom while
still catching a real bug (a wrong mask or a missing LayerNorm changes logits by O(1)).
"""

import copy

import pytest
import torch

from model.attention import MultiHeadAttention
from model.fast import (
    CudaLayerNorm,
    CudaMultiHeadAttention,
    check_inference_only,
    use_baseline,
    use_cuda_kernels,
)
from model.generate import generate
from model.gpt import GPT_CONFIG_124M, GPTModel
from model.layers import LayerNorm
from model.load_weights import DEFAULT_PATH, load_gpt2_weights
from model.tokenizer import Tokenizer

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

TINY = dict(vocab_size=300, context_length=64, emb_dim=64, n_heads=4, n_layers=2, drop_rate=0.0, qkv_bias=True)
FULL = {**GPT_CONFIG_124M, "drop_rate": 0.0}
LOGIT_TOL = dict(atol=1e-3, rtol=1e-3)
MODES = {"layernorm": dict(layernorm=True, attention=False),
         "attention": dict(layernorm=False, attention=True),
         "both": dict(layernorm=True, attention=True)}


def count(model, cls):
    return sum(type(m) is cls for m in model.modules())


def tiny_model():
    torch.manual_seed(0)
    return GPTModel(TINY).eval()


# ---------------------------------------------------------------- CPU-capable tests


def test_conversion_swaps_the_right_modules_and_is_reversible():
    model = tiny_model()
    n_ln, n_att = count(model, LayerNorm), count(model, MultiHeadAttention)
    assert (n_ln, n_att) == (2 * TINY["n_layers"] + 1, TINY["n_layers"])

    use_cuda_kernels(model, layernorm=True, attention=False)
    assert count(model, CudaLayerNorm) == n_ln and count(model, MultiHeadAttention) == n_att
    use_baseline(model)
    use_cuda_kernels(model, layernorm=False, attention=True)
    assert count(model, CudaMultiHeadAttention) == n_att and count(model, LayerNorm) == n_ln
    use_cuda_kernels(model, layernorm=True, attention=True)  # idempotent / adds the other part
    assert count(model, CudaLayerNorm) == n_ln and count(model, CudaMultiHeadAttention) == n_att
    assert use_cuda_kernels(model) is model  # returns the same model
    use_baseline(model)
    assert count(model, LayerNorm) == n_ln and count(model, MultiHeadAttention) == n_att


def test_state_dict_keys_and_tensors_are_identical_after_conversion():
    model = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    keys_before = list(model.state_dict().keys())
    use_cuda_kernels(model)
    after = model.state_dict()
    assert list(after.keys()) == keys_before  # same names, same order
    for k, v in after.items():
        assert torch.equal(v, before[k]), k
    # the same weights must load unchanged into a converted model
    other = use_cuda_kernels(GPTModel(TINY).eval())
    other.load_state_dict(before)
    for k, v in other.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_parameters_are_the_same_objects_after_conversion():
    model = tiny_model()
    ids = {n: id(p) for n, p in model.named_parameters()}
    use_cuda_kernels(model)
    assert {n: id(p) for n, p in model.named_parameters()} == ids


@pytest.mark.parametrize("mode", MODES)
def test_cpu_inputs_fall_back_to_baseline_with_identical_results(mode):
    model = tiny_model()
    ids = torch.randint(0, 300, (2, 17))
    with torch.no_grad():
        expected = model(ids)
        use_cuda_kernels(model, **MODES[mode])
        assert torch.equal(model(ids), expected)  # exactly the same code ran


def test_cpu_fallback_keeps_autograd_and_dropout_working():
    torch.manual_seed(0)
    att = MultiHeadAttention(64, 64, 4, dropout=0.5, qkv_bias=True)  # training mode, dropout 0.5
    use_cuda_kernels(att_holder := torch.nn.ModuleList([att]))
    assert type(att_holder[0]) is CudaMultiHeadAttention
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = att_holder[0](x)  # no error: CPU uses the baseline path
    out.sum().backward()
    assert x.grad is not None


def test_return_weights_uses_the_baseline_path():
    torch.manual_seed(0)
    att = MultiHeadAttention(64, 64, 4, qkv_bias=True).eval()
    x = torch.randn(2, 8, 64)
    expected_out, expected_w = att(x, return_weights=True)
    att = use_cuda_kernels(torch.nn.ModuleList([att]))[0]
    out, w = att(x, return_weights=True)
    assert torch.equal(out, expected_out) and torch.equal(w, expected_w)


def test_check_inference_only_errors():
    layer = torch.nn.Linear(4, 4)  # parameters require grad by default
    x = torch.zeros(1, 4)
    with pytest.raises(RuntimeError, match="forward-only"):
        check_inference_only("demo", [x], layer)  # grad mode on + parameters need grad
    with torch.no_grad():
        check_inference_only("demo", [x], layer)  # fine without autograd
    for p in layer.parameters():
        p.requires_grad_(False)
    check_inference_only("demo", [x], layer)  # no gradients needed: fine
    with pytest.raises(RuntimeError, match="forward-only"):
        check_inference_only("demo", [torch.zeros(1, 4, requires_grad=True)], layer)  # input needs grad
    layer.train()
    with pytest.raises(RuntimeError, match="dropout"):
        check_inference_only("demo", [x], layer, dropout_p=0.1)  # training mode with dropout
    check_inference_only("demo", [x], layer, dropout_p=0.0)  # training mode, no dropout: fine
    layer.eval()
    check_inference_only("demo", [x], layer, dropout_p=0.1)  # eval mode: dropout is off


# ---------------------------------------------------------------- GPU tests


@pytest.fixture(scope="module")
def gpu_model():
    torch.manual_seed(0)
    return GPTModel(FULL).cuda().eval()


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("T", [1, 64, 1000, 1024])
def test_converted_logits_match_baseline(gpu_model, mode, batch, T):
    g = torch.Generator(device="cuda").manual_seed(T * 10 + batch)
    ids = torch.randint(0, FULL["vocab_size"], (batch, T), device="cuda", generator=g)
    with torch.no_grad():
        expected = gpu_model(ids)
        use_cuda_kernels(gpu_model, **MODES[mode])
        try:
            out = gpu_model(ids)
        finally:
            use_baseline(gpu_model)
    assert out.shape == expected.shape == (batch, T, FULL["vocab_size"])
    torch.testing.assert_close(out, expected, **LOGIT_TOL)


@needs_cuda
def test_state_dict_unchanged_on_the_full_gpu_model(gpu_model):
    keys = list(gpu_model.state_dict().keys())
    use_cuda_kernels(gpu_model)
    try:
        assert list(gpu_model.state_dict().keys()) == keys
    finally:
        use_baseline(gpu_model)


@needs_cuda
def test_the_kernels_really_run_on_cuda_inputs(gpu_model, monkeypatch):
    # Guards against a silent fallback: count calls into the two kernels.
    import kernels.build as kb

    calls = {"ln": 0, "att": 0}
    real_ln, real_att = kb.layernorm_v1, kb.attention_v2
    monkeypatch.setattr(kb, "layernorm_v1", lambda *a, **k: (calls.__setitem__("ln", calls["ln"] + 1), real_ln(*a, **k))[1])
    monkeypatch.setattr(kb, "attention_v2", lambda *a, **k: (calls.__setitem__("att", calls["att"] + 1), real_att(*a, **k))[1])
    ids = torch.randint(0, FULL["vocab_size"], (1, 32), device="cuda")
    use_cuda_kernels(gpu_model)
    try:
        with torch.no_grad():
            gpu_model(ids)
    finally:
        use_baseline(gpu_model)
    assert calls == {"ln": 2 * FULL["n_layers"] + 1, "att": FULL["n_layers"]}


@needs_cuda
def test_autograd_and_training_errors_fire_on_the_kernel_path():
    torch.manual_seed(0)
    att = use_cuda_kernels(torch.nn.ModuleList([MultiHeadAttention(768, 768, 12, dropout=0.0, qkv_bias=True)]))[0].cuda()
    ln = use_cuda_kernels(torch.nn.ModuleList([LayerNorm(768)]))[0].cuda()
    x = torch.randn(2, 16, 768, device="cuda")
    # grad mode on and the parameters require grad: error from both modules
    with pytest.raises(RuntimeError, match="forward-only"):
        att(x)
    with pytest.raises(RuntimeError, match="forward-only"):
        ln(x)
    with torch.no_grad():
        att.eval()(x)  # fine
        ln(x)
    # training mode with dropout > 0 is an error even without autograd
    att_drop = use_cuda_kernels(torch.nn.ModuleList([MultiHeadAttention(768, 768, 12, dropout=0.1, qkv_bias=True)]))[0].cuda().train()
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="dropout"):
            att_drop(x)
        att_drop.eval()(x)  # eval mode: dropout off, fine


@needs_cuda
def test_unsupported_cases_fall_back_without_error():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 64, device="cuda")
    # head_dim 16 (not 64): attention uses the baseline, so the result is bit-identical
    base = MultiHeadAttention(64, 64, 4, qkv_bias=True).cuda().eval()
    with torch.no_grad():
        expected = base(x)
        conv = use_cuda_kernels(torch.nn.ModuleList([base]), layernorm=False)[0]
        assert type(conv) is CudaMultiHeadAttention
        assert torch.equal(conv(x), expected)
    # float64 on CUDA: LayerNorm falls back
    ln = LayerNorm(64).cuda().double().eval()
    xd = torch.randn(3, 64, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        expected = ln(xd)
        ln = use_cuda_kernels(torch.nn.ModuleList([ln]))[0]
        assert type(ln) is CudaLayerNorm and torch.equal(ln(xd), expected)
    # return_weights=True on CUDA: baseline path, same weights returned
    att = MultiHeadAttention(768, 768, 12, qkv_bias=True).cuda().eval()
    x2 = torch.randn(1, 32, 768, device="cuda")
    with torch.no_grad():
        eo, ew = att(x2, return_weights=True)
        att = use_cuda_kernels(torch.nn.ModuleList([att]))[0]
        o, w = att(x2, return_weights=True)
    assert torch.equal(o, eo) and torch.equal(w, ew)


@needs_cuda
def test_greedy_generation_with_real_gpt2_weights_matches_baseline():
    """Same tokens from the baseline and the fully converted model: fixed prompt, 30 greedy
    tokens, the real pinned GPT-2 weights. On Kaggle the runner has already downloaded and
    SHA-256-verified the weights (and fails loudly if it cannot); here, missing weights
    skip only so a laptop without the 548 MB file can still run the other tests."""
    if not DEFAULT_PATH.exists():
        pytest.skip(f"GPT-2 weights not downloaded ({DEFAULT_PATH}); the Kaggle runner downloads them")
    model = GPTModel(FULL).eval()
    load_gpt2_weights(model, DEFAULT_PATH)
    model = model.cuda()
    prompt = torch.tensor([Tokenizer().encode("Every effort moves you")], device="cuda")
    expected = generate(model, prompt, max_new_tokens=30)  # greedy, baseline
    use_cuda_kernels(model)
    try:
        out = generate(model, prompt, max_new_tokens=30)
        with torch.no_grad():
            converted_logits = model(expected)
        use_baseline(model)
        with torch.no_grad():
            baseline_logits = model(expected)
    finally:
        use_baseline(model)
    assert out.shape == expected.shape == (1, prompt.shape[1] + 30)
    assert torch.equal(out, expected), "converted model generated different tokens"
    torch.testing.assert_close(converted_logits, baseline_logits, **LOGIT_TOL)


def test_deepcopy_of_a_converted_model_keeps_the_conversion():
    model = use_cuda_kernels(tiny_model())
    clone = copy.deepcopy(model)
    assert count(clone, CudaLayerNorm) == count(model, CudaLayerNorm) > 0
