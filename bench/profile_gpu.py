"""GPU profile of one baseline GPT-2 forward pass: where does the CUDA time go?

    python bench/profile_gpu.py --out bench/results/profile_gpu_t4.csv

Needs a CUDA GPU (run on Kaggle via kaggle/run_tests.py). THIS REPLACES THE CPU-ONLY PROFILE
(bench/profile_cpu.py) FOR DECIDING WHICH OPERATIONS THE CUDA KERNELS SHOULD TARGET: a CPU
profile does not predict GPU behaviour (see LEARN.md entries 14 and 20).

WHAT IT DOES. Profiles the PLAIN PyTorch model (random weights, batch 4, T = 1024, float32) with
torch.profiler (CPU + CUDA activities). Every model component is wrapped in a named scope
(bench/profile_cpu.py: attach_scopes) and each CPU-side op is assigned to its innermost scope
and operation type (categorize). The CUDA time spent in the GPU kernels that an op launched is
read from the profiler's per-op "self device time", so the shares are shares of GPU KERNEL time,
not of wall-clock time (kernel launches overlap and the CPU can be idle or the bottleneck).

AMDAHL'S LAW. If a fraction f of the time can be made s times faster and nothing else changes,
the end-to-end speedup is 1 / ((1 - f) + f / s), and with s -> infinity it can never exceed
1 / (1 - f). Here f = LayerNorm share + attention-core share (scores matmul, mask/scale/copies,
softmax, weights @ V). The Linear layers (q/k/v/output projections, feed-forward, output head)
are NOT touched by our kernels and stay in the (1 - f) part. This script prints and saves both
the upper bound (s = infinity) and a prediction using the per-kernel speedups we measured on
this GPU (defaults below, from bench/results: LayerNorm v1 vs the unfused LayerNorm about 4.0x at
8192 to 32768 rows; attention v2 vs unfused attention 3.83x at T = 1024, B = 4, H = 12). The
measured end-to-end speedup (bench/bench_model.py) must not exceed the bound.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.profile_cpu import CATEGORIES, attach_scopes, categorize  # noqa: E402
from model.gpt import GPT_CONFIG_124M, GPTModel  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
B, T = 4, 1024
ITERS = 3

# The reader-facing grouping: operation type -> fine categories from profile_cpu.CATEGORIES.
GROUPS = {
    "linear/matmul (q,k,v,out projections, feed-forward, output head)":
        ["attention_projections", "feed_forward_matmuls", "output_head"],
    "attention core (scores matmul, scale/mask/copies, softmax, weights@V)":
        ["attention_matmuls", "softmax", "attention_other"],
    "LayerNorm": ["layernorm"],
    "GELU": ["gelu"],
    "other (embeddings, residual adds, feed-forward misc)":
        ["embeddings", "feed_forward_other", "residual_and_other"],
}
LN_GROUP, ATT_GROUP = "LayerNorm", "attention core (scores matmul, scale/mask/copies, softmax, weights@V)"


def self_device_us(ev) -> float:
    """CUDA time (microseconds) spent in kernels launched directly by this CPU-side op."""
    for name in ("self_device_time_total", "self_cuda_time_total"):  # new name first
        v = getattr(ev, name, None)
        if v is not None:
            return float(v)
    raise RuntimeError("this PyTorch's profiler events expose no self device time attribute")


def kernel_us(ev) -> float:
    for name in ("device_time_total", "cuda_time_total", "self_device_time_total"):
        v = getattr(ev, name, None)
        if v:
            return float(v)
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "profile_gpu.csv")
    ap.add_argument("--ln-speedup", type=float, default=4.0, help="measured LayerNorm v1 vs unfused (see docstring)")
    ap.add_argument("--attn-speedup", type=float, default=3.83, help="measured attention v2 vs unfused at T=1024")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available: run this on Kaggle/Colab.")

    torch.manual_seed(0)
    model = GPTModel({**GPT_CONFIG_124M, "drop_rate": 0.0}).cuda().eval()
    ids = torch.randint(0, GPT_CONFIG_124M["vocab_size"], (B, T), device="cuda")
    handles = attach_scopes(model)
    try:
        with torch.no_grad():
            for _ in range(3):
                model(ids)  # warm-up
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(ITERS):
                    model(ids)
                torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    by_cat, by_kernel = defaultdict(float), defaultdict(float)
    kernel_total = 0.0
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CPU:
            by_cat[categorize(ev)] += self_device_us(ev)
        elif ev.device_type == torch.autograd.DeviceType.CUDA:
            us = kernel_us(ev)
            kernel_total += us
            by_kernel[ev.name] += us
    attributed = sum(by_cat.values())
    if attributed <= 0:
        raise RuntimeError("no CUDA time could be attributed to any model component; "
                           "the profiler API differs from what this script expects")
    coverage = attributed / kernel_total if kernel_total > 0 else float("nan")
    ms = {c: by_cat.get(c, 0.0) / 1e3 / ITERS for c in CATEGORIES}
    total_ms = sum(ms.values())
    unattributed_ms = max(kernel_total - attributed, 0.0) / 1e3 / ITERS

    rows = []
    for group, cats in GROUPS.items():
        g = sum(ms[c] for c in cats)
        rows.append({"level": "group", "name": group, "cuda_ms_per_forward": round(g, 3),
                     "share_pct": round(100 * g / total_ms, 2)})
        for c in cats:
            rows.append({"level": "category", "name": c, "cuda_ms_per_forward": round(ms[c], 3),
                         "share_pct": round(100 * ms[c] / total_ms, 2)})
    rows.append({"level": "total", "name": "all attributed CUDA kernel time", "cuda_ms_per_forward": round(total_ms, 3),
                 "share_pct": 100.0})
    group_ms = {g: sum(ms[c] for c in cats) for g, cats in GROUPS.items()}
    f_ln, f_att = group_ms[LN_GROUP] / total_ms, group_ms[ATT_GROUP] / total_ms
    f = f_ln + f_att
    bound = 1 / (1 - f)
    predicted = 1 / ((1 - f) + f_ln / args.ln_speedup + f_att / args.attn_speedup)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["level", "name", "cuda_ms_per_forward", "share_pct"])
        w.writeheader()
        w.writerows(rows)
    top = sorted(by_kernel.items(), key=lambda kv: -kv[1])[:15]
    meta = {
        "what": f"GPU profile of the baseline GPT-2 124M forward pass, B={B}, T={T}, float32, random weights",
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "iters_profiled": ITERS,
        "attributed_cuda_ms_per_forward": round(total_ms, 3),
        "all_kernel_ms_per_forward": round(kernel_total / 1e3 / ITERS, 3),
        "attribution_coverage": None if coverage != coverage else round(coverage, 3),
        "layernorm_share": round(f_ln, 4), "attention_core_share": round(f_att, 4),
        "amdahl_upper_bound_speedup_if_both_were_free": round(bound, 3),
        "assumed_kernel_speedups": {"layernorm": args.ln_speedup, "attention_core": args.attn_speedup},
        "amdahl_predicted_speedup_with_assumed_kernel_speedups": round(predicted, 3),
        "top_15_kernels_ms_per_forward": [[n[:90], round(us / 1e3 / ITERS, 3)] for n, us in top],
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nGPU profile, baseline GPT-2 124M, B={B}, T={T} ({torch.cuda.get_device_name()})")
    for r in rows:
        indent = "  " if r["level"] == "category" else ""
        print(f"{indent}{r['name'][:70]:70s} {r['cuda_ms_per_forward']:9.3f} ms  {r['share_pct']:6.2f}%")
    print(f"\nattribution coverage (attributed / all kernel time): {meta['attribution_coverage']}; "
          f"kernel time not linked to a model op: {unattributed_ms:.3f} ms/forward")
    print(f"LayerNorm {100 * f_ln:.1f}% + attention core {100 * f_att:.1f}% = {100 * f:.1f}% of GPU time")
    print(f"AMDAHL: upper bound if both became free: {bound:.3f}x;  predicted with measured kernel speedups "
          f"(LayerNorm {args.ln_speedup}x, attention {args.attn_speedup}x): {predicted:.3f}x")
    print("top kernels:", *[f"{us / 1e3 / ITERS:8.3f} ms  {n[:80]}" for n, us in top], sep="\n  ")
    print(f"wrote {args.out} and {args.out.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
