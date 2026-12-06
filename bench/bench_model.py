"""End-to-end benchmark of the GPT-2 124M model with and without our CUDA kernels.

    python bench/bench_model.py --out bench/results/model_bench_t4.csv

Needs a CUDA GPU (run on Kaggle via kaggle/run_tests.py). Random weights are used: timing
does not depend on the weight values.

WHAT IS MEASURED
  forward  one forward pass (logits for every position) at batch 1 and 4 and T = 128, 512, 1024,
           for four configurations of the SAME model instance (model/fast.py class swap):
             baseline        plain PyTorch (model.layers / model.attention)
             layernorm_only  LayerNorm v1 kernel everywhere (25 LayerNorms)
             attention_only  attention v2 kernel as the attention core (12 layers)
             both
           Columns: latency (median/min/max over repeats), peak extra GPU memory during one
           call, tokens/s (batch*T / latency), speedup vs the baseline at the same shape, and the
           largest absolute logit difference vs the baseline (a kernel is never timed if its
           logits differ from the baseline by more than atol = rtol = 1e-3).
  generate greedy generation of 64 new tokens with model.generate.generate (NO KV cache: every
           step re-runs the full window), baseline vs both, for a short prompt (4 tokens) and a
           512-token prompt. Columns: seconds, new tokens per second, and whether the generated
           tokens equal the baseline's (random weights make near-ties possible; informative only).

WHAT THIS DOES NOT SHOW: training (the kernels are forward-only), real-weight accuracy (the
tests check that), float16/tensor-core paths, a KV-cache decode, or other GPUs.

METHOD. Same as the other benchmarks: warm-up calls (which also trigger the JIT compile of the
extensions), CUDA events around a batch of calls, torch.cuda.synchronize() before reading,
several repeats, median reported. Peak memory = torch.cuda.max_memory_allocated() during one call
minus the memory allocated before it (so the 0.5 GB of weights is not included).
"""

import argparse
import csv
import gc
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.fast import use_baseline, use_cuda_kernels  # noqa: E402
from model.generate import generate  # noqa: E402
from model.gpt import GPT_CONFIG_124M, GPTModel  # noqa: E402
from model.tokenizer import Tokenizer  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CONFIGS = {
    "baseline": None,
    "layernorm_only": dict(layernorm=True, attention=False),
    "attention_only": dict(layernorm=False, attention=True),
    "both": dict(layernorm=True, attention=True),
}
BATCHES = [1, 4]
SEQ_LENS = [128, 512, 1024]
WARMUP, REPEATS, ITERS = 3, 5, 5
NEW_TOKENS = 64
GEN_PROMPT_LENS = [4, 512]  # 4 = the usual short prompt; 512 = forward passes where the kernels matter more
TOL = 1e-3


def configure(model, config: str):
    use_baseline(model)
    if CONFIGS[config] is not None:
        use_cuda_kernels(model, **CONFIGS[config])
    return model


def time_ms(fn) -> list:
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
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) / ITERS)
    return out


def peak_extra_mb(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return (peak - base) / 2**20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "model_bench.csv")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available: run this on Kaggle/Colab.")

    dev = torch.cuda.get_device_name()
    print(f"device: {dev}  torch {torch.__version__}")
    torch.manual_seed(0)
    model = GPTModel({**GPT_CONFIG_124M, "drop_rate": 0.0}).cuda().eval()
    vocab = GPT_CONFIG_124M["vocab_size"]
    rows = []

    def add(**kw):
        row = {"device": dev, "kind": "", "config": "", "batch": "", "T": "", "median_ms": "", "min_ms": "",
               "max_ms": "", "tokens_per_s": "", "peak_extra_MB": "", "speedup_vs_baseline": "",
               "max_abs_logit_diff_vs_baseline": "", "note": ""}
        row.update(kw)
        rows.append(row)

    # ---------------------------------------------------------------- forward pass
    with torch.no_grad():
        for batch in BATCHES:
            for T in SEQ_LENS:
                g = torch.Generator(device="cuda").manual_seed(batch * 10_000 + T)
                ids = torch.randint(0, vocab, (batch, T), device="cuda", generator=g)
                base_logits = configure(model, "baseline")(ids)
                base_median = None
                for config in CONFIGS:
                    configure(model, config)
                    logits = model(ids)
                    diff = (logits - base_logits).abs().max().item()
                    torch.testing.assert_close(logits, base_logits, atol=TOL, rtol=TOL)  # never time a wrong model
                    del logits
                    ms = time_ms(lambda: model(ids))
                    mem = peak_extra_mb(lambda: model(ids))
                    med = statistics.median(ms)
                    if config == "baseline":
                        base_median = med
                    add(kind="forward", config=config, batch=batch, T=T, median_ms=round(med, 3),
                        min_ms=round(min(ms), 3), max_ms=round(max(ms), 3),
                        tokens_per_s=round(batch * T / (med / 1e3)), peak_extra_MB=round(mem, 1),
                        speedup_vs_baseline=round(base_median / med, 3),
                        max_abs_logit_diff_vs_baseline=f"{diff:.2e}")
                    print(f"forward B={batch} T={T:5d} {config:15s} {med:9.2f} ms  "
                          f"x{base_median / med:5.2f} vs baseline  peak extra {mem:8.1f} MB  maxdiff {diff:.1e}", flush=True)
                del base_logits
                gc.collect()
                torch.cuda.empty_cache()

        # ------------------------------------------------------------ generation
        tok = Tokenizer()
        short = torch.tensor([tok.encode("Every effort moves you")], device="cuda")
        for plen in GEN_PROMPT_LENS:
            g = torch.Generator(device="cuda").manual_seed(plen)
            prompt = short if plen == short.shape[1] else torch.randint(0, vocab, (1, plen), device="cuda", generator=g)
            reference = None
            base_tps = None
            for config in ("baseline", "both"):
                configure(model, config)
                generate(model, prompt, max_new_tokens=4)  # warm-up (also compiles the kernels)
                torch.cuda.synchronize()
                times, out = [], None
                for _ in range(3):
                    t0 = time.perf_counter()
                    out = generate(model, prompt, max_new_tokens=NEW_TOKENS)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                med = statistics.median(times)
                tps = NEW_TOKENS / med
                if config == "baseline":
                    reference, base_tps = out, tps
                same = bool(torch.equal(out, reference))
                add(kind="generate", config=config, batch=1, T=plen, median_ms=round(med * 1e3, 1),
                    min_ms=round(min(times) * 1e3, 1), max_ms=round(max(times) * 1e3, 1),
                    tokens_per_s=round(tps, 2), speedup_vs_baseline=round(tps / base_tps, 3),
                    note=f"{NEW_TOKENS} new tokens, no KV cache, prompt {plen} tokens; tokens equal baseline: {same}")
                print(f"generate prompt={plen:4d} {config:9s} {med:7.2f} s  {tps:7.2f} new tokens/s  "
                      f"x{tps / base_tps:5.2f}  tokens equal baseline: {same}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
