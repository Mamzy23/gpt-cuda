"""Time our CUDA LayerNorm kernels (v0 naive, v1 warp shuffle) against PyTorch's F.layer_norm (and our unfused
model/layers.py LayerNorm, the baseline from the CPU profile).

    python bench/bench_layernorm.py            # writes bench/results/layernorm_bench.csv

Needs a CUDA GPU (run on Kaggle via kaggle/run_tests.py).

METHOD. GPU launches are asynchronous: the Python call returns before the kernel has
finished, so a plain time.perf_counter() would measure only the launch. We time with
CUDA events recorded on the stream and call torch.cuda.synchronize() before reading
them. Each measurement: WARMUP untimed calls (first calls include compilation, cache
and clock ramp-up), then ITERS back-to-back calls timed as one batch (divided by ITERS),
repeated REPEATS times. We report median, min and max over the repeats.

EFFECTIVE BANDWIDTH counts the minimum traffic: read x once + write y once
(2 * rows * D * 4 bytes), ignoring scale/shift. A T4 peaks near 320 GB/s, so a value
near that means the op is memory-bound and cannot get much faster.
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.layers import LayerNorm  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
D = 768  # GPT-2 small
# rows = batch * tokens. 1024 is one full-context sequence; the others show scaling.
ROWS = [128, 1024, 8192, 32768]
WARMUP, ITERS, REPEATS = 20, 100, 7


def time_ms(fn) -> list:
    """Milliseconds per call for each of REPEATS repeats."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(ITERS):
            fn()
        end.record()
        torch.cuda.synchronize()  # wait until the GPU has actually finished
        out.append(start.elapsed_time(end) / ITERS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "layernorm_bench.csv")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available: run this on Kaggle/Colab.")

    from kernels.build import layernorm_v0, layernorm_v1

    dev = torch.cuda.get_device_name()
    print(f"device: {dev}  torch {torch.__version__}")
    ours_ref = LayerNorm(D).cuda().eval()
    scale, shift = ours_ref.scale.detach(), ours_ref.shift.detach()
    rows_out = []
    for rows in ROWS:
        x = torch.randn(rows, D, device="cuda")
        impls = {
            "cuda_v0": lambda: layernorm_v0(x, scale, shift, 1e-5),
            "cuda_v1": lambda: layernorm_v1(x, scale, shift, 1e-5),
            "F.layer_norm": lambda: F.layer_norm(x, (D,), scale, shift, 1e-5),
            "model.LayerNorm (unfused)": lambda: ours_ref(x),
        }
        with torch.no_grad():
            # never time a wrong kernel
            for k in ("cuda_v0", "cuda_v1"):
                torch.testing.assert_close(impls[k](), impls["F.layer_norm"](), atol=1e-5, rtol=1e-5)
            for name, fn in impls.items():
                ms = time_ms(fn)
                med = statistics.median(ms)
                row = {
                    "device": dev, "rows": rows, "D": D, "impl": name,
                    "median_ms": round(med, 5), "min_ms": round(min(ms), 5), "max_ms": round(max(ms), 5),
                    "effective_GBps": round(2 * rows * D * 4 / (med / 1e3) / 1e9, 1),
                }
                rows_out.append(row)
                print(f"rows={rows:6d} {name:28s} {med:9.5f} ms  {row['effective_GBps']:7.1f} GB/s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
