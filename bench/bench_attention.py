"""Time our CUDA attention kernels (v0 naive, v1 tiled, v2 online softmax) against our unfused
PyTorch attention core and against F.scaled_dot_product_attention (SDPA), and record peak
extra GPU memory.

    python bench/bench_attention.py --out bench/results/attention_bench_t4_v0_v1_v2.csv

Needs a CUDA GPU (run on Kaggle via kaggle/run_tests.py). Writes the CSV plus a sidecar
<name>.meta.json describing which SDPA backends exist on this GPU.

WHAT IS COMPARED (all float32, causal, B=4, H=12, Dh=64, T = 128 .. 4096):
  cuda_v0              our naive kernel, kernels/attention_v0.cu (one block per query row)
  cuda_v1              our tiled kernel, kernels/attention_v1.cu (8 query rows per block, K/V
                       streamed through shared memory in 32-key tiles; T <= 1200, so it is
                       recorded as "n/a: T limit" above that)
  cuda_v2              our online-softmax kernel, kernels/attention_v2.cu (64 query rows per
                       block, 4x2 / 4x4 register blocking; no T limit)
  unfused (PyTorch)    the core of model/attention.py: q@k^T, scale, mask, softmax, @v.
                       Materializes the full (B,H,T,T) score matrix (several times). If it
                       runs out of GPU memory the row is recorded as OOM instead of crashing.
  sdpa (default)       F.scaled_dot_product_attention(is_causal=True) with PyTorch's own choice
                       of backend. Which backend that was is recorded (see below).
  sdpa[BACKEND]        the same call forced onto one backend, for each backend that works on
                       this GPU. PyTorch's FlashAttention backend needs Ampere or newer, so it
                       is expected to be unavailable on a Turing T4; we check, not assume.

WHICH SDPA BACKEND RAN. Two independent checks: (1) for each backend we try
`with sdpa_kernel(backend): F.sdpa(...)` and record whether it raises; (2) we profile the
default call and record the names of the CUDA kernels it launched. Both go in the meta file
and in the `note` column of the CSV.

METHOD. Same as bench_layernorm.py: warm-up calls, CUDA events around a batch of calls,
torch.cuda.synchronize() before reading them, several repeats; we report median/min/max
of the per-call milliseconds. Before timing, the kernel's output is checked against SDPA.

PEAK MEMORY. `peak_extra_MB` = peak torch.cuda memory allocated during ONE call, minus the
memory that was already allocated before it (q, k, v, and the mask-free inputs). It
includes the output tensor (B*H*T*Dh*4 bytes), which every implementation must have. It
does not include the CUDA context or memory used inside cuBLAS workspaces that PyTorch's
allocator does not see.
"""

import argparse
import csv
import gc
import json
import statistics
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS = Path(__file__).resolve().parent / "results"
B, H, DH = 4, 12, 64
SEQ_LENS = [128, 256, 512, 1024, 2048, 4096]
WARMUP, REPEATS = 5, 7
V1_MAX_T = 1200  # attention_v1.cu keeps whole score rows in shared memory


def iters_for(T: int) -> int:
    """Calls per timed repeat: fewer at long T, where one call takes tens to hundreds of ms."""
    return 20 if T <= 1024 else 10 if T <= 2048 else 5


def unfused_attention(q, k, v):
    """Same operations, in the same order, as the core of model/attention.py (eval mode)."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1)  # (B, H, T, T)
    scores = scores / q.shape[-1] ** 0.5
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


def time_ms(fn, iters: int) -> list:
    """Milliseconds per call, one value per repeat."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) / iters)
    return out


def peak_extra_mb(fn) -> float:
    fn()  # warm-up so one-time allocations (cuBLAS workspace, lazy init) are not counted
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return (peak - base) / 2**20


def probe_sdpa_backends(q, k, v):
    """Which SDPA backends work for this call on this GPU, and which kernels the default launches."""
    works = {}
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, name, None)
        if backend is None:
            works[name] = "not in this PyTorch"
            continue
        try:
            # Only THESE probe calls are silenced: when a backend cannot run, PyTorch prints
            # UserWarnings explaining why, and they would bury real errors. The exception text
            # is still recorded in `works`. The timed calls stay unfiltered.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with sdpa_kernel(backend):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
            works[name] = "ok"
        except torch.cuda.OutOfMemoryError:
            works[name] = "out of memory while probing (not a statement about support)"
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 - any failure means "not usable here"
            works[name] = "unavailable: " + str(e).strip().splitlines()[0][:120]
    F.scaled_dot_product_attention(q, k, v, is_causal=True)  # warm-up outside the profiler
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
    kernels = sorted({e.key for e in prof.key_averages() if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA})
    low = " ".join(kernels).lower()
    if "flash" in low:
        guess = "FLASH_ATTENTION"
    elif "efficient" in low or "mem_eff" in low or "cutlass" in low:
        guess = "EFFICIENT_ATTENTION"
    elif "cudnn" in low:
        guess = "CUDNN_ATTENTION"
    else:
        guess = "MATH (or unrecognized: see kernel names)"
    return works, kernels, guess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "attention_bench_v0_v1_v2.csv")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available: run this on Kaggle/Colab.")

    from kernels.build import attention_v0, attention_v1, attention_v2

    dev = torch.cuda.get_device_name()
    print(f"device: {dev}  torch {torch.__version__}  B={B} H={H} Dh={DH}")
    g = torch.Generator(device="cuda").manual_seed(0)
    rows_out, meta = [], {"device": dev, "torch": torch.__version__, "B": B, "H": H, "Dh": DH}

    def record(T, name, note, ms=None, mem=None):
        rows_out.append({
            "device": dev, "B": B, "H": H, "T": T, "Dh": DH, "impl": name,
            "median_ms": "" if ms is None else round(statistics.median(ms), 4),
            "min_ms": "" if ms is None else round(min(ms), 4),
            "max_ms": "" if ms is None else round(max(ms), 4),
            "peak_extra_MB": "" if mem is None else round(mem, 1), "note": note,
        })
        shown = "          -" if ms is None else f"{statistics.median(ms):9.4f}"
        print(f"T={T:5d} {name:24s} {shown} ms   peak extra "
              f"{'-' if mem is None else format(mem, '8.1f')} MB   {note}", flush=True)

    with torch.no_grad():
        for T in SEQ_LENS:
            q, k, v = (torch.randn(B, H, T, DH, device="cuda", generator=g) for _ in range(3))
            works, kernels, guess = probe_sdpa_backends(q, k, v)
            meta[f"T={T}"] = {"sdpa_backends": works, "sdpa_default_kernels": kernels, "sdpa_default_backend_guess": guess}
            print(f"\nT={T}: SDPA backends {works}\n      default SDPA launched {kernels} -> {guess}")

            impls = {"cuda_v0": (lambda: attention_v0(q, k, v), "")}
            if T <= V1_MAX_T:
                impls["cuda_v1"] = (lambda: attention_v1(q, k, v), "")
            impls["cuda_v2"] = (lambda: attention_v2(q, k, v), "")
            impls["unfused (PyTorch)"] = (lambda: unfused_attention(q, k, v), "materializes (B,H,T,T) scores")
            impls["sdpa (default)"] = (lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), f"ran: {guess}")
            for name, status in works.items():
                if status == "ok" and name != "MATH":  # MATH is the unfused path; skip the duplicate
                    backend = getattr(SDPBackend, name)

                    def forced(backend=backend):
                        with sdpa_kernel(backend):
                            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

                    impls[f"sdpa[{name}]"] = (forced, "forced backend")

            # never time a wrong kernel (SDPA's memory-efficient kernel is the reference)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            for k_name in ("cuda_v0", "cuda_v1", "cuda_v2"):
                if k_name in impls:
                    torch.testing.assert_close(impls[k_name][0](), ref, atol=1e-4, rtol=1e-4)
            del ref

            iters = iters_for(T)
            for name, (fn, note) in impls.items():
                try:
                    ms = time_ms(fn, iters)
                    mem = peak_extra_mb(fn)
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    record(T, name, "OOM (CUDA out of memory)")
                    continue
                record(T, name, note, ms, mem)
            if T > V1_MAX_T:
                record(T, "cuda_v1", f"n/a: T limit ({V1_MAX_T})")
            del q, k, v
            gc.collect()
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {args.out} and {args.out.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()