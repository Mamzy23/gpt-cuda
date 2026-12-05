import torch
from torch.utils.flop_counter import FlopCounterMode

from bench.profile_cpu import CATEGORIES, matmul_gflops, profile_forward
from model.gpt import GPTModel

CFG = dict(vocab_size=300, context_length=64, emb_dim=64, n_heads=4, n_layers=2,
           drop_rate=0.0, qkv_bias=True)


def small_profile(T=32, iters=2):
    torch.manual_seed(0)
    model = GPTModel(CFG).eval()
    ids = torch.randint(0, 300, (1, T))
    return model, ids, profile_forward(model, ids, iters)


def test_every_category_is_reported_and_the_expected_ones_are_nonzero():
    _, _, (ms, ops, wall) = small_profile()
    assert list(ms) == CATEGORIES
    for c in ("attention_projections", "attention_matmuls", "softmax", "layernorm", "gelu",
              "feed_forward_matmuls", "embeddings", "output_head"):
        assert ms[c] > 0, c
    assert all(v >= 0 for v in ms.values())
    assert wall > 0


def test_ops_land_in_the_right_category():
    _, _, (ms, ops, wall) = small_profile()
    # The big matmul ops must be filed under matmul categories, softmax under softmax.
    assert ("softmax", "aten::_softmax") in ops
    assert ("attention_matmuls", "aten::bmm") in ops
    assert not any(cat == "softmax" and op == "aten::bmm" for cat, op in ops)
    assert not any(cat == "layernorm" and "mm" in op for cat, op in ops)  # LayerNorm has no matmul
    assert not any(cat == "gelu" and "mm" in op for cat, op in ops)  # GELU is elementwise
    # per-op times add up to the category times (scope bookkeeping aside)
    per_cat = {}
    for (cat, _), (t, _n) in ops.items():
        per_cat[cat] = per_cat.get(cat, 0.0) + t
    for c, t in per_cat.items():
        assert t <= ms[c] + 1e-9


def test_hooks_are_removed_after_profiling():
    model, ids, _ = small_profile()
    mods = list(model.modules())
    assert all(len(m._forward_hooks) == 0 and len(m._forward_pre_hooks) == 0 for m in mods)


def test_analytic_matmul_flops_match_pytorch_flop_counter():
    """Independent check of matmul_gflops against PyTorch's own FLOP counter."""
    torch.manual_seed(0)
    model = GPTModel(CFG).eval()
    for T in (16, 40):
        ids = torch.randint(0, 300, (1, T))
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(ids)
        ours = sum(matmul_gflops(CFG, T).values()) * 1e9
        assert ours == counter.get_total_flops()