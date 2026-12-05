"""CPU profile of one GPT-2 forward pass, grouped by the kind of operation.

    python bench/profile_cpu.py                 # writes bench/results/cpu_profile*.csv
    python bench/profile_cpu.py --seq-lens 64 256 --repeats 2

WHAT THIS IS, AND IS NOT
This runs on the CPU. It tells us where a CPU spends its time on OUR plain PyTorch
implementation. It does NOT predict what a GPU will do: GPUs have far more arithmetic
throughput relative to memory bandwidth, launch kernels asynchronously, and run
different libraries (cuBLAS), so the ranking of operations can change completely.
The real profiling for the CUDA work has to be repeated on a GPU.

HOW IT WORKS
torch.profiler records every low-level ("aten") op with its own (self) CPU time, and
the parent/child tree of calls. We wrap each model component in a named scope
(`record_function("scope:attention")`, ...) with forward hooks. Every op is then
assigned to the INNERMOST scope that contains it, and, inside attention and
feed-forward, split further by which aten op it is part of (linear / matmul / softmax).
"""

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `model` imports work as a script
from model.gpt import GPT_CONFIG_124M, GPTModel  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

CATEGORIES = [
    "attention_projections",  # q, k, v and output Linear layers (matmul + bias)
    "attention_matmuls",  # Q @ K^T and weights @ V (the two T x T matmuls)
    "softmax",  # softmax over the scores
    "attention_other",  # scale, mask, head split/merge copies, dropout
    "layernorm",  # all LayerNorm ops (mean, var, sub, sqrt, div, scale, shift)
    "gelu",  # the GELU elementwise ops
    "feed_forward_matmuls",  # the two Linear layers (D->4D, 4D->D)
    "feed_forward_other",  # anything else inside the feed-forward scope
    "embeddings",  # token + position lookup and add
    "output_head",  # final (D -> 50257) projection to logits
    "residual_and_other",  # residual additions and everything outside a scope
]

# --------------------------------------------------------------------------- scopes


def attach_scopes(model: GPTModel) -> list:
    """Wrap components in profiler scopes via forward hooks. Returns hook handles."""
    targets = [(model.emb, "embeddings"), (model.final_norm, "layernorm"), (model.out_head, "output_head")]
    for block in model.trf_blocks:
        targets += [
            (block.norm1, "layernorm"),
            (block.norm2, "layernorm"),
            (block.att, "attention"),
            (block.ff, "feed_forward"),
            (block.ff.layers[1], "gelu"),  # GELU sits inside feed_forward: innermost scope wins
        ]
    handles = []
    for module, name in targets:
        stack = []  # one open scope at a time per module; list for clarity

        def pre(mod, args, name=name, stack=stack):
            ctx = record_function(f"scope:{name}")
            ctx.__enter__()
            stack.append(ctx)

        def post(mod, args, out, stack=stack):
            stack.pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    return handles


def categorize(event) -> str:
    """Category of one profiler event, from its parent chain."""
    chain = []  # names from the event itself up to the root
    e = event
    while e is not None:
        chain.append(e.name)
        e = e.cpu_parent
    scope = next((n.removeprefix("scope:") for n in chain if n.startswith("scope:")), None)
    if scope is None:
        return "residual_and_other"
    below = chain[: next(i for i, n in enumerate(chain) if n.startswith("scope:"))]  # ops under the scope
    if scope == "attention":
        # Order matters: a Linear may contain a matmul internally; call it a projection.
        if "aten::linear" in below:
            return "attention_projections"
        if "aten::softmax" in below:
            return "softmax"
        if "aten::matmul" in below:
            return "attention_matmuls"
        return "attention_other"
    if scope == "feed_forward":
        return "feed_forward_matmuls" if "aten::linear" in below else "feed_forward_other"
    return scope  # layernorm, gelu, embeddings, output_head


# --------------------------------------------------------------------------- measurement


def profile_forward(model: GPTModel, ids: torch.Tensor, iters: int):
    """Profile `iters` forward passes. Returns (ms per forward by category,
    {(category, aten op): [total_us, calls]} per forward, profiled wall ms per forward)."""
    handles = attach_scopes(model)
    try:
        with torch.no_grad():
            model(ids)  # warm-up: allocator, thread pool, lazy init
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                t0 = time.perf_counter()
                for _ in range(iters):
                    model(ids)
                wall = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()  # never leave hooks on the model

    by_cat = defaultdict(float)
    by_op = defaultdict(lambda: [0.0, 0])
    for ev in prof.events():
        if ev.name.startswith("scope:"):
            cat = categorize(ev)
            by_cat[cat] += ev.self_cpu_time_total  # tiny: the scope's own bookkeeping
            continue
        cat = categorize(ev)
        by_cat[cat] += ev.self_cpu_time_total
        rec = by_op[(cat, ev.name)]
        rec[0] += ev.self_cpu_time_total
        rec[1] += 1
    ms = {c: by_cat.get(c, 0.0) / 1e3 / iters for c in CATEGORIES}
    ops = {k: [v[0] / 1e3 / iters, v[1] / iters] for k, v in by_op.items()}  # ms/forward, calls/forward
    return ms, ops, wall * 1e3 / iters


def time_unprofiled(model: GPTModel, ids: torch.Tensor, iters: int) -> float:
    """Wall ms per forward without the profiler (to show how much the profiler costs)."""
    with torch.no_grad():
        model(ids)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(ids)
    return (time.perf_counter() - t0) * 1e3 / iters


def matmul_gflops(cfg: dict, T: int, B: int = 1) -> dict:
    """Analytic FLOPs of the matrix multiplies (2*m*n*k each), in GFLOP, per forward.
    Our attention computes the FULL T x T score matrix (no skipping of the masked half)."""
    D, L, V = cfg["emb_dim"], cfg["n_layers"], cfg["vocab_size"]
    g = lambda flops: flops / 1e9
    return {
        "attention_projections": g(L * 4 * 2 * B * T * D * D),  # q, k, v, out
        "attention_matmuls": g(L * 2 * 2 * B * T * T * D),  # Q@K^T and A@V, summed over heads
        "feed_forward_matmuls": g(L * 2 * 2 * B * T * D * 4 * D),
        "output_head": g(2 * B * T * D * V),
    }


def iterations_for(T: int) -> int:
    return 10 if T <= 128 else 5 if T <= 512 else 3


# --------------------------------------------------------------------------- main


def run(seq_lens, repeats, cfg):
    torch.manual_seed(0)
    model = GPTModel(cfg).eval()  # random weights: timing does not depend on weight values
    rows, op_rows, meta_runs = [], [], []
    for T in seq_lens:
        ids = torch.randint(0, cfg["vocab_size"], (1, T))
        iters = iterations_for(T)
        per_cat = defaultdict(list)
        per_op = defaultdict(list)
        calls = {}
        walls, covers = [], []
        for _ in range(repeats):
            ms, ops, wall = profile_forward(model, ids, iters)
            for c in CATEGORIES:
                per_cat[c].append(ms[c])
            for k, (t, n) in ops.items():
                per_op[k].append(t)
                calls[k] = n
            walls.append(wall)
            covers.append(sum(ms.values()) / wall)
        unprof = time_unprofiled(model, ids, iters)

        med = {c: statistics.median(per_cat[c]) for c in CATEGORIES}
        total = sum(med.values())
        gflop = matmul_gflops(cfg, T)
        for c in CATEGORIES:
            gf = gflop.get(c)
            rows.append({
                "seq_len": T,
                "category": c,
                "ms_per_forward": round(med[c], 3),
                "share_pct": round(100 * med[c] / total, 2),
                "ms_min": round(min(per_cat[c]), 3),
                "ms_max": round(max(per_cat[c]), 3),
                "matmul_gflop": "" if gf is None else round(gf, 3),
                "achieved_gflops": "" if gf is None or med[c] == 0 else round(gf / (med[c] / 1e3), 1),
            })
        for (cat, op), vals in sorted(per_op.items(), key=lambda kv: -statistics.median(kv[1])):
            t = statistics.median(vals)
            op_rows.append({
                "seq_len": T, "category": cat, "aten_op": op,
                "calls_per_forward": round(calls[(cat, op)], 1),
                "ms_per_forward": round(t, 3), "share_pct": round(100 * t / total, 2),
            })
        meta_runs.append({
            "seq_len": T, "iters_per_repeat": iters, "repeats": repeats,
            "profiled_ms_per_forward": round(statistics.median(walls), 2),
            "unprofiled_ms_per_forward": round(unprof, 2),
            "profiler_overhead_x": round(statistics.median(walls) / unprof, 2),
            "sum_of_op_self_time_over_wall": round(statistics.median(covers), 3),
        })
        print(f"T={T:5d}  unprofiled {unprof:8.1f} ms/forward  "
              f"(profiled {statistics.median(walls):8.1f} ms)", flush=True)
    return rows, op_rows, meta_runs


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--repeats", type=int, default=3, help="independent profiles per length (median is reported)")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    cfg = {**GPT_CONFIG_124M, "drop_rate": 0.0}
    rows, op_rows, runs = run(args.seq_lens, args.repeats, cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "cpu_profile.csv", rows)
    write_csv(args.out / "cpu_profile_ops.csv", op_rows)
    meta = {
        "what": "CPU profile of the plain PyTorch GPT-2 124M forward pass (random weights, batch 1, float32)",
        "warning": "CPU only. Does not predict GPU behaviour; repeat on a GPU for the CUDA work.",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "cpu": platform.processor(),
        "runs": runs,
    }
    (args.out / "cpu_profile_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {args.out}/cpu_profile.csv, cpu_profile_ops.csv, cpu_profile_meta.json")


if __name__ == "__main__":
    main()
