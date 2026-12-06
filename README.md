# GPT-2 (124M) from scratch, with hand-written CUDA kernels

A GPT-2 124M model written from scratch in PyTorch, loading the OpenAI weights, plus hand-written CUDA kernels for LayerNorm and for
causal self-attention, wired into the model for inference and benchmarked on a Tesla T4 (fp32).

**Headline:** on a Tesla T4, the full-model forward pass at batch 4, T = 1024 takes 448.558 ms in plain PyTorch and 350.914 ms with our two kernels,
a **1.278x** speedup (`model_bench_t4.csv`). Context: only the attention core (scores, mask, softmax, weights times V) and LayerNorm were replaced.
The matmuls (Linear layers), GELU and everything else still run in PyTorch, and they are most of the time. The kernels are forward-only (no backward pass).

## What is built

- GPT-2 124M from scratch in PyTorch (`model/`): BPE tokenizer via tiktoken, sliding-window dataloader, token and positional embeddings,
  causal multi-head attention, LayerNorm, GELU feed-forward, residual blocks, text generation.
- Loading of the OpenAI GPT-2 weights from a pinned Hugging Face revision (`607a30d783df`) with a SHA-256 check of the file.
- Correctness against the reference (rasbt/LLMs-from-scratch, see Credits): logits match within a stated tolerance in the tests (1e-4 for whole-network float32 comparisons),
  the maximum absolute logit difference with the real weights was 6.1e-5, and greedy generated text is identical to the reference's.
- CUDA kernels (`kernels/`), each version kept: LayerNorm v0 and v1, attention v0, v1 and v2, loaded with `torch.utils.cpp_extension.load` and tested against PyTorch.
- Wiring (`model/fast.py`): `use_cuda_kernels(model)` swaps the model's LayerNorms and attention cores in place; `use_baseline(model)` swaps back. State dict keys
  are unchanged, so the same weights load. Unsupported inputs (CPU, other dtypes, head size other than 64) fall back to PyTorch.
- 134 GPU kernel tests passed on the T4 (Kaggle) in the last run, listed in `LOG.md`; the model tests that compare against the reference run on a CPU.

## Kernels

| Kernel | What it does | What changed from the previous version |
|---|---|---|
| LayerNorm v0 (`kernels/layernorm_v0.cu`) | one block per row, mean and variance by a simple loop | baseline for the kernels |
| LayerNorm v1 (`kernels/layernorm_v1.cu`) | same, with warp-shuffle reductions (`__shfl_down_sync`) and a small shared-memory step to combine warps | replaces the serial reduction in thread 0 |
| Attention v0 (`kernels/attention_v0.cu`) | one block per (batch, head, query row); scores in shared memory, stable softmax, weighted sum over V | naive baseline; re-reads K and V from global memory for every query row |
| Attention v1 (`kernels/attention_v1.cu`) | 8 query rows per block, K and V streamed through shared memory in tiles of 32 keys, causal tiles skipped, exact softmax | fewer global reads; whole score rows live in shared memory, so T is limited to 1200 |
| Attention v2 (`kernels/attention_v2.cu`) | online softmax (running max and sum, FlashAttention-style), 64 query rows by 32-key tiles per block, register blocking, float4 loads | no T limit; ptxas reports 191 registers per thread, 0 bytes spilled, 41,600 bytes of shared memory |

All kernels are float32 on CUDA cores (no tensor cores). Attention supports head size 64 only. Explanations of each kernel are in `LEARN.md`.

## Results

All numbers: Tesla T4, torch 2.11.0+cu130, nvcc 13.0, fp32, median of repeats (method below). "Speedup" always means the baseline time divided by the new time.

### Attention core (B = 4, H = 12, Dh = 64, causal)

Source: `bench/results/attention_bench_t4_v0_v1_v2_rerun.csv`. "unfused PyTorch" is our plain implementation that materializes the (B, H, T, T) score matrix. "SDPA default"
is `F.scaled_dot_product_attention`; on this GPU it ran PyTorch's CUTLASS memory-efficient fp32 kernel (FlashAttention and cuDNN attention are
unavailable on sm75). The same backend report is in `attention_bench_t4_v0_v1_v2.meta.json`.

| T | v0 ms | v1 ms | v2 ms | unfused PyTorch ms | SDPA default ms | v2 time / SDPA time | unfused time / v2 time | unfused peak extra MB | v2 peak extra MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2.073 (unstable) | 0.1475 | 0.0826 | 0.2084 | 0.0724 | 1.14 | 2.52 | 7.5 | 1.5 |
| 256 | 3.5364 | 0.5671 | 0.2437 | 0.6746 | 0.2175 | 1.12 | 2.77 | 27.1 | 3.0 |
| 512 | 13.8888 | 2.1982 | 0.7695 | 2.5944 | 0.6877 | 1.12 | 3.37 | 102.2 | 6.0 |
| 1024 | 54.7287 | 9.8851 | 2.7331 | 10.4881 | 2.3844 | 1.15 | 3.84 | 397.0 | 12.0 |
| 2048 | 219.4424 | n/a (T > 1200) | 10.3713 | 41.2337 | 9.0812 | 1.14 | 3.98 | 1564.0 | 24.0 |
| 4096 | 948.5238 | n/a (T > 1200) | 42.7005 | 178.5843 | 36.9476 | 1.16 | 4.18 | 6208.0 | 48.0 |

### LayerNorm (D = 768)

Source: `bench/results/layernorm_bench_t4_v0_v1_rerun3.csv`. GB/s is effective bandwidth (bytes read plus written divided by time).

| rows (D = 768) | v0 ms | v1 ms | F.layer_norm ms | unfused model.LayerNorm ms | v0 GB/s | v1 GB/s | F.layer_norm GB/s | v1 time / F.layer_norm time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.01583 | 0.01597 | 0.01416 | 0.09733 | 49.7 | 49.2 | 55.6 | 1.13 |
| 1024 (noisy) | 0.05532 | 0.04495 | 0.03617 | 0.14641 | 113.7 | 140.0 | 174.0 | 1.24 |
| 8192 | 0.28474 | 0.25192 | 0.21453 | 1.07814 | 176.8 | 199.8 | 234.6 | 1.17 |
| 32768 | 1.12503 | 0.99247 | 0.84255 | 4.18513 | 179.0 | 202.9 | 238.9 | 1.18 |

### Full model forward pass (GPT-2 124M, random weights)

Source: `bench/results/model_bench_t4.csv`. Same model instance, modules swapped in place; every configuration's logits were checked against the baseline before timing.

| batch | T | baseline ms | LayerNorm kernel only ms | attention kernel only ms | both ms | speedup of both vs baseline | max abs logit diff vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 14.107 | 13.1 | 13.56 | 12.903 | 1.093 | 1.83e-04 |
| 1 | 512 | 51.871 | 50.628 | 46.899 | 45.967 | 1.128 | 1.83e-04 |
| 1 | 1024 | 115.791 | 114.052 | 94.687 | 92.713 | 1.249 | 2.75e-04 |
| 4 | 128 | 46.65 | 46.074 | 45.616 | 45.092 | 1.035 | 2.44e-04 |
| 4 | 512 | 202.667 | 199.177 | 181.738 | 175.424 | 1.155 | 2.14e-04 |
| 4 | 1024 | 448.558 | 437.301 | 358.688 | 350.914 | 1.278 | 3.05e-04 |

### Greedy generation, 64 new tokens (no KV cache)

Source: `bench/results/model_bench_t4.csv`. `generate()` re-runs the whole window for every new token, so this is not a realistic inference speed.

| prompt tokens | config | seconds for 64 new tokens | new tokens/s | speedup vs baseline | tokens equal baseline |
|---|---:|---:|---:|---:|---:|
| 4 | baseline | 0.82 | 78.24 | 1.0 | True |
| 4 | both | 0.56 | 114.07 | 1.458 | True |
| 512 | baseline | 3.83 | 16.69 | 1.0 | True |
| 512 | both | 3.36 | 19.02 | 1.14 | True |

### Where the baseline's GPU time goes

Source: `bench/results/profile_gpu_t4.csv`. The profiler attributes 516.501 ms per forward pass to model components, which is more than the measured
448.558 ms wall time of the baseline forward pass, so these shares are approximate (see open questions).

| operation type (baseline model, B=4, T=1024) | CUDA ms per forward (profiler) | share % |
|---|---:|---:|
| linear/matmul (q,k,v,out projections, feed-forward, output head) | 270.872 | 52.44 |
| attention core (scores matmul, scale/mask/copies, softmax, weights@V) | 165.96 | 32.13 |
| LayerNorm | 17.566 | 3.4 |
| GELU | 57.474 | 11.13 |
| other (embeddings, residual adds, feed-forward misc) | 4.629 | 0.9 |

## Where this loses

- **Attention v2 is slower than PyTorch's default `F.scaled_dot_product_attention`** at every length tested, by 12% to 16% (T = 1024: 2.7331 ms vs 2.3844 ms; T = 4096: 42.7005 ms vs 36.9476 ms). On the T4 that SDPA call runs PyTorch's CUTLASS memory-efficient fp32 kernel (`fmha_cutlassF_f32_aligned_64x64_rf_sm75`), not FlashAttention. The cause of the gap is not measured.
- **LayerNorm v1 is slower than `F.layer_norm`**: 202.9 GB/s vs 238.9 GB/s at 32768 rows (15% lower bandwidth, 1.18x the time), and 199.8 GB/s vs 234.6 GB/s at 8192 rows. Across four earlier runs the gap was 9% to 19%. The cause is not measured.
- **The kernel does not make the whole model much faster.** At B = 4, T = 1024 the model forward pass is 1.278x with both kernels; the LayerNorm kernel alone gives 1.026x and the attention kernel alone 1.251x. At B = 4, T = 128 the gain is 1.035x. The Linear layers (matmuls) are untouched and are most of the GPU time.
- **Attention v1 is only a small gain over the unfused PyTorch attention at T = 1024** (9.8851 ms vs 10.4881 ms, 1.06x) and cannot run above T = 1200; v0 is slower than the unfused version (54.7287 ms at T = 1024).
- **No memory gain end to end.** Peak extra memory of the full model is the same with and without the kernels (798.0 MB vs 798.0 MB at B = 4, T = 1024). The kernel-level memory saving (table above) does not show up in the model benchmark.
- **Results come from one T4 and a few sessions.** LayerNorm at 1024 rows and attention v0 at T = 128 are noisy (v0 at T = 128: median 2.073 ms, min 1.5148 ms, max 2.4966 ms). `F.layer_norm` at 32768 rows varied by about 14% between four sessions.

## Method

- Each benchmark does warm-up calls (which also compile the extensions), then times batches of calls with CUDA events, calls `torch.cuda.synchronize()` before
  reading, repeats several times, and reports the median (min and max are in the CSVs). One GPU (device 0) is used.
- Hardware and software: one Tesla T4 (compute capability 7.5), PyTorch 2.11.0+cu130, nvcc 13.0, `TORCH_CUDA_ARCH_LIST=7.5`.
- Everything is float32. The SDPA reference is PyTorch's CUTLASS memory-efficient kernel for fp32, which is what PyTorch picks on this GPU. FlashAttention is not the baseline.
- The model benchmark uses random weights (timing does not depend on weight values); the real-weights check is in the tests.
- Peak memory is the extra `torch.cuda.max_memory_allocated()` during one call, not counting the weights.
- A kernel is never timed unless its output matches the baseline within the tolerance (1e-4 for attention, 1e-5 for LayerNorm kernels, 1e-3 for model logits).

## Limitations and open questions

- **Profile mismatch.** The GPU profile attributes more time (516.501 ms) than the baseline forward pass takes (448.558 ms), and its list of top kernels contains
  profiler ranges named `scope:`. So the operation shares are approximate, and the Amdahl numbers computed from them (1.357x predicted,
  1.551x upper bound) inherit that error. The measured 1.278x is inside the range I estimated before the profile ran but below the predicted value.
  Cause unknown; a fix is planned in `profile_gpu.py`.
- **Generation speedup is not understood.** With a 4-token prompt the converted model generates 1.458x as many tokens per second, while a single forward pass
  at B = 1, T = 128 improves by 1.093x. One hypothesis is that CPU kernel-launch overhead dominates at tiny T and the fused kernels launch fewer kernels.
  **This is untested.** With a 512-token prompt the generation gain is 1.14x. There is no KV cache.
- No backward pass: the kernels are for inference only; a converted module raises an error if gradients are needed.
- Head size is fixed at 64; attention v1 supports T up to 1200 only (v2 has no such limit).
- Tested only on a Tesla T4; results may differ on other GPUs. Kernels were not tuned with Nsight Compute, and the reasons for the remaining gaps to PyTorch are hypotheses.
- No fp16 or tensor-core path.

## How to reproduce

**Local (CPU only, Windows or Linux).**

```
git clone https://github.com/Mamzy23/gpt-cuda.git
cd gpt-cuda
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The model tests compare against the reference implementation, which is not stored in this repository (`reference/` is git-ignored). Get it with
`git clone https://github.com/rasbt/LLMs-from-scratch.git reference` (the tests were written against commit `f03d8e8feab1`). The real-weights tests need the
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
