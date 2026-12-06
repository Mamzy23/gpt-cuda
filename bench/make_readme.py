"""Generate README.md from the CSVs in bench/results/. Every table and every measured number in the
README comes from here, none is typed by hand.

    python bench/make_readme.py            # writes README.md at the repo root

For each experiment the newest COMPLETE result file is used (named under its table):
  attention  attention_bench_t4_v0_v1_v2_rerun.csv   (v0, v1, v2, unfused, SDPA; T = 128..4096)
  LayerNorm  layernorm_bench_t4_v0_v1_rerun3.csv
  model      model_bench_t4.csv
  profile    profile_gpu_t4.csv (+ .meta.json)
Prose numbers that are NOT from a CSV (register counts, shared-memory bytes, T limit, test counts,
the logits difference vs the reference) are taken from LEARN.md / LOG.md and are listed in FACTS below.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
ATT_FILE = "attention_bench_t4_v0_v1_v2_rerun.csv"
LN_FILE = "layernorm_bench_t4_v0_v1_rerun3.csv"
MODEL_FILE = "model_bench_t4.csv"
PROF_FILE = "profile_gpu_t4.csv"

# Facts that are not in a CSV; each is recorded in LEARN.md / LOG.md (entry or session in the comment).
FACTS = {
    "regs": 191, "smem_bytes": 41_600, "spills": 0,  # LEARN 19 / LOG: ptxas -v on the T4 build
    "v1_max_T": 1200,  # LEARN 18
    "gpu_tests": 134,  # LOG session 11: 13 + 21 + 26 + 15 + 20 + 39
    "ref_logit_diff": "6.1e-5",  # LOG: real weights, our model vs the reference loader's model
    "ref_commit": "f03d8e8feab1afdd9ac303e3e5c4a9d0dd6397ee",
    "weights_commit": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
}


def rd(name):
    with open(RES / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


att, ln, model = rd(ATT_FILE), rd(LN_FILE), rd(MODEL_FILE)
prof = rd(PROF_FILE)
prof_meta = json.loads((RES / "profile_gpu_t4.meta.json").read_text(encoding="utf-8"))
A = lambda T, impl, col="median_ms": next(r[col] for r in att if r["T"] == str(T) and r["impl"] == impl)
Af = lambda T, impl, col="median_ms": float(A(T, impl, col))
L = lambda rows, impl, col="median_ms": next(r[col] for r in ln if r["rows"] == str(rows) and r["impl"] == impl)
Lf = lambda rows, impl, col="median_ms": float(L(rows, impl, col))
M = lambda b, T, cfg, col="median_ms": next(r[col] for r in model if r["kind"] == "forward" and r["batch"] == str(b)
                                            and r["T"] == str(T) and r["config"] == cfg)
Ts = [128, 256, 512, 1024, 2048, 4096]
device = att[0]["device"]

# ------------------------------------------------------------------ tables
att_rows = []
for T in Ts:
    v1 = A(T, "cuda_v1") or "n/a (T > %d)" % FACTS["v1_max_T"]
    note = " (unstable)" if T == 128 else ""
    att_rows.append([T, A(T, "cuda_v0") + note, v1, A(T, "cuda_v2"), A(T, "unfused (PyTorch)"), A(T, "sdpa (default)"),
                     f"{Af(T, 'cuda_v2') / Af(T, 'sdpa (default)'):.2f}", f"{Af(T, 'unfused (PyTorch)') / Af(T, 'cuda_v2'):.2f}",
                     A(T, "unfused (PyTorch)", "peak_extra_MB"), A(T, "cuda_v2", "peak_extra_MB")])
att_table = md(["T", "v0 ms", "v1 ms", "v2 ms", "unfused PyTorch ms", "SDPA default ms", "v2 time / SDPA time",
                "unfused time / v2 time", "unfused peak extra MB", "v2 peak extra MB"], att_rows)

ln_rows = []
for r in (128, 1024, 8192, 32768):
    note = " (noisy)" if r == 1024 else ""
    ln_rows.append([str(r) + note, L(r, "cuda_v0"), L(r, "cuda_v1"), L(r, "F.layer_norm"), L(r, "model.LayerNorm (unfused)"),
                    L(r, "cuda_v0", "effective_GBps"), L(r, "cuda_v1", "effective_GBps"), L(r, "F.layer_norm", "effective_GBps"),
                    f"{Lf(r, 'cuda_v1') / Lf(r, 'F.layer_norm'):.2f}"])
ln_table = md(["rows (D = 768)", "v0 ms", "v1 ms", "F.layer_norm ms", "unfused model.LayerNorm ms", "v0 GB/s", "v1 GB/s",
               "F.layer_norm GB/s", "v1 time / F.layer_norm time"], ln_rows)

model_rows = []
for b in (1, 4):
    for T in (128, 512, 1024):
        model_rows.append([b, T, M(b, T, "baseline"), M(b, T, "layernorm_only"), M(b, T, "attention_only"), M(b, T, "both"),
                           M(b, T, "both", "speedup_vs_baseline"), M(b, T, "both", "max_abs_logit_diff_vs_baseline")])
model_table = md(["batch", "T", "baseline ms", "LayerNorm kernel only ms", "attention kernel only ms", "both ms",
                  "speedup of both vs baseline", "max abs logit diff vs baseline"], model_rows)

gen = [r for r in model if r["kind"] == "generate"]
gen_table = md(["prompt tokens", "config", "seconds for 64 new tokens", "new tokens/s", "speedup vs baseline", "tokens equal baseline"],
               [[r["T"], r["config"], f"{float(r['median_ms']) / 1000:.2f}", r["tokens_per_s"], r["speedup_vs_baseline"],
                 r["note"].rsplit(": ", 1)[1]] for r in gen])

prof_table = md(["operation type (baseline model, B=4, T=1024)", "CUDA ms per forward (profiler)", "share %"],
                [[r["name"], r["cuda_ms_per_forward"], r["share_pct"]] for r in prof if r["level"] == "group"])

# ------------------------------------------------------------------ headline and "where this loses"
b_ms, both_ms = float(M(4, 1024, "baseline")), float(M(4, 1024, "both"))
headline = M(4, 1024, "both", "speedup_vs_baseline")
att_only, ln_only = M(4, 1024, "attention_only", "speedup_vs_baseline"), M(4, 1024, "layernorm_only", "speedup_vs_baseline")
loses = []
ratios = [Af(T, "cuda_v2") / Af(T, "sdpa (default)") for T in Ts]
loses.append(f"- **Attention v2 is slower than PyTorch's default `F.scaled_dot_product_attention`** at every length tested, by "
             f"{100 * (min(ratios) - 1):.0f}% to {100 * (max(ratios) - 1):.0f}% (T = 1024: {A(1024, 'cuda_v2')} ms vs {A(1024, 'sdpa (default)')} ms; "
             f"T = 4096: {A(4096, 'cuda_v2')} ms vs {A(4096, 'sdpa (default)')} ms). On the T4 that SDPA call runs PyTorch's CUTLASS "
             f"memory-efficient fp32 kernel (`fmha_cutlassF_f32_aligned_64x64_rf_sm75`), not FlashAttention. The cause of the gap is not measured.")
loses.append(f"- **LayerNorm v1 is slower than `F.layer_norm`**: {L(32768, 'cuda_v1', 'effective_GBps')} GB/s vs {L(32768, 'F.layer_norm', 'effective_GBps')} GB/s "
             f"at 32768 rows ({100 * (1 - Lf(32768, 'cuda_v1', 'effective_GBps') / Lf(32768, 'F.layer_norm', 'effective_GBps')):.0f}% lower bandwidth, "
             f"{Lf(32768, 'cuda_v1') / Lf(32768, 'F.layer_norm'):.2f}x the time), and {L(8192, 'cuda_v1', 'effective_GBps')} GB/s vs "
             f"{L(8192, 'F.layer_norm', 'effective_GBps')} GB/s at 8192 rows. Across four earlier runs the gap was 9% to 19%. The cause is not measured.")
loses.append(f"- **The kernel does not make the whole model much faster.** At B = 4, T = 1024 the model forward pass is {headline}x with both kernels; "
             f"the LayerNorm kernel alone gives {ln_only}x and the attention kernel alone {att_only}x. At B = 4, T = 128 the gain is "
             f"{M(4, 128, 'both', 'speedup_vs_baseline')}x. The Linear layers (matmuls) are untouched and are most of the GPU time.")
loses.append(f"- **Attention v1 is only a small gain over the unfused PyTorch attention at T = 1024** ({A(1024, 'cuda_v1')} ms vs {A(1024, 'unfused (PyTorch)')} ms, "
             f"{Af(1024, 'unfused (PyTorch)') / Af(1024, 'cuda_v1'):.2f}x) and cannot run above T = {FACTS['v1_max_T']}; v0 is slower than the unfused version "
             f"({A(1024, 'cuda_v0')} ms at T = 1024).")
loses.append(f"- **No memory gain end to end.** Peak extra memory of the full model is the same with and without the kernels "
             f"({M(4, 1024, 'baseline', 'peak_extra_MB')} MB vs {M(4, 1024, 'both', 'peak_extra_MB')} MB at B = 4, T = 1024). The kernel-level memory saving "
             f"(table above) does not show up in the model benchmark.")
loses.append(f"- **Results come from one T4 and a few sessions.** LayerNorm at 1024 rows and attention v0 at T = 128 are noisy "
             f"(v0 at T = 128: median {A(128, 'cuda_v0')} ms, min {A(128, 'cuda_v0', 'min_ms')} ms, max {A(128, 'cuda_v0', 'max_ms')} ms). "
             f"`F.layer_norm` at 32768 rows varied by about 14% between four sessions.")
loses_txt = "\n".join(loses)

gen_short = [r for r in gen if r["T"] == "4" and r["config"] == "both"][0]
gen_long = [r for r in gen if r["T"] == "512" and r["config"] == "both"][0]
attributed, wall = prof_meta["attributed_cuda_ms_per_forward"], b_ms

README = f"""# GPT-2 (124M) from scratch, with hand-written CUDA kernels

A GPT-2 124M model written from scratch in PyTorch, loading the OpenAI weights, plus hand-written CUDA kernels for LayerNorm and for
causal self-attention, wired into the model for inference and benchmarked on a Tesla T4 (fp32).

**Headline:** on a {device}, the full-model forward pass at batch 4, T = 1024 takes {b_ms} ms in plain PyTorch and {both_ms} ms with our two kernels,
a **{headline}x** speedup (`{MODEL_FILE}`). Context: only the attention core (scores, mask, softmax, weights times V) and LayerNorm were replaced.
The matmuls (Linear layers), GELU and everything else still run in PyTorch, and they are most of the time. The kernels are forward-only (no backward pass).

## What is built

- GPT-2 124M from scratch in PyTorch (`model/`): BPE tokenizer via tiktoken, sliding-window dataloader, token and positional embeddings,
  causal multi-head attention, LayerNorm, GELU feed-forward, residual blocks, text generation.
- Loading of the OpenAI GPT-2 weights from a pinned Hugging Face revision (`{FACTS['weights_commit'][:12]}`) with a SHA-256 check of the file.
- Correctness against the reference (rasbt/LLMs-from-scratch, see Credits): logits match within a stated tolerance in the tests (1e-4 for whole-network float32 comparisons),
  the maximum absolute logit difference with the real weights was {FACTS['ref_logit_diff']}, and greedy generated text is identical to the reference's.
- CUDA kernels (`kernels/`), each version kept: LayerNorm v0 and v1, attention v0, v1 and v2, loaded with `torch.utils.cpp_extension.load` and tested against PyTorch.
- Wiring (`model/fast.py`): `use_cuda_kernels(model)` swaps the model's LayerNorms and attention cores in place; `use_baseline(model)` swaps back. State dict keys
  are unchanged, so the same weights load. Unsupported inputs (CPU, other dtypes, head size other than 64) fall back to PyTorch.
- {FACTS['gpu_tests']} GPU kernel tests passed on the T4 (Kaggle) in the last run, listed in `LOG.md`; the model tests that compare against the reference run on a CPU.

## Kernels

| Kernel | What it does | What changed from the previous version |
|---|---|---|
| LayerNorm v0 (`kernels/layernorm_v0.cu`) | one block per row, mean and variance by a simple loop | baseline for the kernels |
| LayerNorm v1 (`kernels/layernorm_v1.cu`) | same, with warp-shuffle reductions (`__shfl_down_sync`) and a small shared-memory step to combine warps | replaces the serial reduction in thread 0 |
| Attention v0 (`kernels/attention_v0.cu`) | one block per (batch, head, query row); scores in shared memory, stable softmax, weighted sum over V | naive baseline; re-reads K and V from global memory for every query row |
| Attention v1 (`kernels/attention_v1.cu`) | 8 query rows per block, K and V streamed through shared memory in tiles of 32 keys, causal tiles skipped, exact softmax | fewer global reads; whole score rows live in shared memory, so T is limited to {FACTS['v1_max_T']} |
| Attention v2 (`kernels/attention_v2.cu`) | online softmax (running max and sum, FlashAttention-style), 64 query rows by 32-key tiles per block, register blocking, float4 loads | no T limit; ptxas reports {FACTS['regs']} registers per thread, {FACTS['spills']} bytes spilled, {FACTS['smem_bytes']:,} bytes of shared memory |

All kernels are float32 on CUDA cores (no tensor cores). Attention supports head size 64 only. Explanations of each kernel are in `LEARN.md`.

## Results

All numbers: {device}, torch 2.11.0+cu130, nvcc 13.0, fp32, median of repeats (method below). "Speedup" always means the baseline time divided by the new time.

### Attention core (B = 4, H = 12, Dh = 64, causal)

Source: `bench/results/{ATT_FILE}`. "unfused PyTorch" is our plain implementation that materializes the (B, H, T, T) score matrix. "SDPA default"
is `F.scaled_dot_product_attention`; on this GPU it ran PyTorch's CUTLASS memory-efficient fp32 kernel (FlashAttention and cuDNN attention are
unavailable on sm75). The same backend report is in `attention_bench_t4_v0_v1_v2.meta.json`.

{att_table}

### LayerNorm (D = 768)

Source: `bench/results/{LN_FILE}`. GB/s is effective bandwidth (bytes read plus written divided by time).

{ln_table}

### Full model forward pass (GPT-2 124M, random weights)

Source: `bench/results/{MODEL_FILE}`. Same model instance, modules swapped in place; every configuration's logits were checked against the baseline before timing.

{model_table}

### Greedy generation, 64 new tokens (no KV cache)

Source: `bench/results/{MODEL_FILE}`. `generate()` re-runs the whole window for every new token, so this is not a realistic inference speed.

{gen_table}

### Where the baseline's GPU time goes

Source: `bench/results/{PROF_FILE}`. The profiler attributes {attributed} ms per forward pass to model components, which is more than the measured
{wall} ms wall time of the baseline forward pass, so these shares are approximate (see open questions).

{prof_table}

## Where this loses

{loses_txt}

## Method

- Each benchmark does warm-up calls (which also compile the extensions), then times batches of calls with CUDA events, calls `torch.cuda.synchronize()` before
  reading, repeats several times, and reports the median (min and max are in the CSVs). One GPU (device 0) is used.
- Hardware and software: one {device} (compute capability 7.5), PyTorch 2.11.0+cu130, nvcc 13.0, `TORCH_CUDA_ARCH_LIST=7.5`.
- Everything is float32. The SDPA reference is PyTorch's CUTLASS memory-efficient kernel for fp32, which is what PyTorch picks on this GPU. FlashAttention is not the baseline.
- The model benchmark uses random weights (timing does not depend on weight values); the real-weights check is in the tests.
- Peak memory is the extra `torch.cuda.max_memory_allocated()` during one call, not counting the weights.
- A kernel is never timed unless its output matches the baseline within the tolerance (1e-4 for attention, 1e-5 for LayerNorm kernels, 1e-3 for model logits).

## Limitations and open questions

- **Profile mismatch.** The GPU profile attributes more time ({attributed} ms) than the baseline forward pass takes ({wall} ms), and its list of top kernels contains
  profiler ranges named `scope:`. So the operation shares are approximate, and the Amdahl numbers computed from them ({prof_meta['amdahl_predicted_speedup_with_assumed_kernel_speedups']}x predicted,
  {prof_meta['amdahl_upper_bound_speedup_if_both_were_free']}x upper bound) inherit that error. The measured {headline}x is inside the range I estimated before the profile ran but below the predicted value.
  Cause unknown; a fix is planned in `profile_gpu.py`.
- **Generation speedup is not understood.** With a 4-token prompt the converted model generates {gen_short['speedup_vs_baseline']}x as many tokens per second, while a single forward pass
  at B = 1, T = 128 improves by {M(1, 128, 'both', 'speedup_vs_baseline')}x. One hypothesis is that CPU kernel-launch overhead dominates at tiny T and the fused kernels launch fewer kernels.
  **This is untested.** With a 512-token prompt the generation gain is {gen_long['speedup_vs_baseline']}x. There is no KV cache.
- No backward pass: the kernels are for inference only; a converted module raises an error if gradients are needed.
- Head size is fixed at 64; attention v1 supports T up to {FACTS['v1_max_T']} only (v2 has no such limit).
- Tested only on a Tesla T4; results may differ on other GPUs. Kernels were not tuned with Nsight Compute, and the reasons for the remaining gaps to PyTorch are hypotheses.
- No fp16 or tensor-core path.

## How to reproduce

**Local (CPU only, Windows or Linux).**

```
git clone https://github.com/Mamzy23/gpt-cuda.git
cd gpt-cuda
python -m venv .venv
.venv\\Scripts\\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The model tests compare against the reference implementation, which is not stored in this repository (`reference/` is git-ignored). Get it with
`git clone https://github.com/rasbt/LLMs-from-scratch.git reference` (the tests were written against commit `{FACTS['ref_commit'][:12]}`). The real-weights tests need the
GPT-2 weights (about 548 MB, SHA-256 verified): `python -c "from model.load_weights import download_gpt2; download_gpt2()"`; they are skipped if the file is absent.
Then run `python -m pytest`. Without a GPU, the kernel tests are skipped automatically.

**GPU (Kaggle, 2x Tesla T4 session with the GPU accelerator and Internet turned on).** In a notebook cell:

```
!git clone https://github.com/Mamzy23/gpt-cuda.git /kaggle/working/gpt-cuda
!python /kaggle/working/gpt-cuda/kaggle/run_tests.py
```

`kaggle/run_tests.py` updates the code, installs the non-torch requirements, builds all kernels, downloads and verifies the weights, runs every kernel test file, runs all benchmarks,
prints the CSVs, and ends with `ALL STEPS PASSED` or `FAILED: <step>`. To run one piece by hand: `python kernels/build.py` (build and smoke test),
`python -m pytest tests/test_attention_v2_kernel.py`, `python bench/bench_model.py --out model_bench.csv`.
To regenerate this README after new results: `python bench/make_readme.py`.

## Repo layout

```
model/     tokenizer, dataloader, embeddings, attention, GPT model, weight loading, generation, fast.py (kernel wiring)
kernels/   CUDA sources (.cu), build.py (JIT build with torch.utils.cpp_extension)
tests/     pytest tests (reference and PyTorch comparisons; kernel tests skip without CUDA)
bench/     benchmark and profile scripts, results/ (CSV and JSON), make_readme.py
kaggle/    run_tests.py: one-cell runner for Kaggle
LEARN.md   study guide, one entry per component
LOG.md     session log
```

## Credits

The model follows Sebastian Raschka's book "Build a Large Language Model (From Scratch)" and the accompanying repository rasbt/LLMs-from-scratch, which is also the
reference our outputs are compared against. The code in `model/` was written for this project and not copied from it. The kernels, tests, benchmarks and the Kaggle runner were written for this project.

This project is released under Apache-2.0 (see LICENSE).
"""
(ROOT / "README.md").write_text(README, encoding="utf-8", newline="\n")
print("wrote README.md", len(README.splitlines()), "lines")
