
## Session 1 (2026-12-04)
**Done**
- Rewrote CLAUDE.md for the build-first workflow; added LEARN.md.
- Kept the hand-built regex tokenizer as `model/simple_tokenizer.py` (learning reference).
- Added `model/tokenizer.py` (GPT-2 BPE via tiktoken) and `model/dataloader.py` (sliding-window dataset + DataLoader), each with pytest tests and a LEARN.md entry.
- `pytest`: 16 passed (CPU).

**Broken / open**
- Nothing broken. The tokenizer is tested against known GPT-2 ids and raw tiktoken, not against the reference's own BPE implementation (reference/ch02/02_bonus_bytepair-encoder), since that one may need downloads.
- Student has not yet answered the LEARN.md questions for entries 1 and 2.

**Next goal:** step 2, token + positional embeddings (`model/embeddings.py`) with a shape test.

## Session 2 (2026-12-04)
**Done**
- Step 2: `model/embeddings.py` (`GPTEmbeddings`: token + learned position embeddings + dropout), `tests/test_embeddings.py` (7 tests), LEARN.md entry 3 with real shapes.
- `pytest`: 23 passed (CPU).

**Broken / open**
- Nothing broken. The reference comparison reuses the reference's `tok_emb`/`pos_emb` modules with copied weights and repeats its forward lines, because the reference computes embeddings inline in `GPTModel.forward` and has no separate module. So it checks our wiring, not independent math. The manual table-lookup test is the independent check.
- Student has not yet answered the LEARN.md questions for entries 1-3.

**Next goal:** step 3, self-attention with causal mask and multi-head attention (`model/attention.py`).
## Session 3 (2026-12-04)
**Done**
- Step 3 in three commits, each with tests and a LEARN.md entry (4, 5, 6):
  - (a) `SelfAttention`: single head, unmasked.
  - (b) `causal=True` mask on `SelfAttention`.
  - (c) `MultiHeadAttention`: always causal, with `out_proj` and attention dropout.
- All in `model/attention.py`, deliberately unfused (full `(B, H, T, T)` scores in memory). It is the baseline for the CUDA attention kernel.
- Tests in `tests/test_attention.py` compare against: the reference `MultiHeadAttention` (copied weights; for one head the reference's mask is zeroed and `out_proj` set to identity), `F.scaled_dot_product_attention`, brute-force Python loops, and a per-head check against `SelfAttention`. Tolerance `atol=rtol=1e-5` (float32).
- `pytest`: 45 passed (CPU).

**Broken / open**
- Nothing broken. Not tested yet: attention dropout in train mode is only checked for "zeroes some weights", not against the reference. No GPU, so no timing numbers exist yet.
- Student has not yet answered the LEARN.md questions for entries 1-6.

**Next goal:** step 4, the full GPT-2 model (LayerNorm, GELU feed-forward, residual blocks) in `model/gpt.py`.
## Session 4 (2026-12-04)
**Done**
- Step 4, one commit per component, each with tests and a LEARN.md entry: LayerNorm (7), GELU (8), FeedForward (9), TransformerBlock (10), full `GPTModel` (11). Parameter count test: **124,439,808** (output head tied to token embedding), rebuilt independently by formula.
- Step 5:
  - `model/load_weights.py`: download of OpenAI GPT-2 small from the pinned Hugging Face commit `607a30d7...`, SHA-256 verified (`248dfc39...`), resumable, written to `weights/gpt2/` (git-ignored); loader maps the checkpoint (transpose, split fused qkv, tied head). LEARN entry 12.
  - `model/generate.py`: greedy / temperature / top-k, context cropping, eos. LEARN entry 13.
- Verified with the real weights: logits match the reference loader's model (max abs diff 6.1e-5), greedy text identical to the reference, loss 4.05 vs 10.83 chance, generated text is coherent English.
- `pytest`: 107 passed (CPU), after downloading the weights. Without the weights file, 4 tests skip.
- Housekeeping commit: stripped a UTF-8 BOM that PowerShell's Set-Content -Encoding utf8 had written into 4 committed files. Two uncommitted files (load_weights.py, 	est_generate.py) had it too and were fixed before their first commit.

**Broken / open**
- Nothing broken. The connection dropped before commit 6; git log and git status showed a clean tree with step 4 complete, so work resumed from there.
- New dependency: `safetensors` (installed with pip into `.venv`; there is no requirements file yet).
- The 4 real-weight tests need `weights/gpt2/model.safetensors` (about 548 MB, not in git). Run `python -c "from model.load_weights import download_gpt2; download_gpt2()"`. It took about 15 min here at roughly 200 KB/s to 1 MB/s.
- Checked against the reference only through the book's loader on the HF copy of the checkpoint, not against OpenAI's original TF files.
- Generation re-runs the whole window each step (no KV cache): about 5.5 s for 30 tokens on CPU. Deliberate.
- Student has not yet answered the LEARN.md questions for entries 1 to 13.

**Next goal:** step 6, profile the model on CPU (`bench/`) to find the slowest operations and decide which ones the CUDA kernels should target.
## Session 5 (2026-12-05)
**Done**
- Step 6, CPU profile. The laptop died mid-step; on restart `bench/profile_cpu.py`, `tests/test_profile_cpu.py` and all three result files in `bench/results/` were already complete (all three sequence lengths present, tests pass), so nothing was re-run or rewritten.
- Added LEARN.md entry 14 (states that a CPU profile does not predict GPU behaviour), `requirements.txt` (pinned to `.venv`; only packages the code imports), this log entry.
- Findings (CPU only): the Linear layers (projections, feed-forward, head) are 59 to 76% of time; attention (matmuls + softmax + mask/scale/copies) grows from about 10% at T = 64 to about 25% at T = 1024; LayerNorm 5 to 11%, GELU 5 to 7%.
- `pytest`: 111 passed (CPU).

**Broken / open**
- Nothing broken. Numbers come from one machine with random weights, 3 repeats, and are noisy (e.g. T = 1024 profiled run was faster than unprofiled).
- None of this says what is slow on a GPU. The profile has to be repeated on Kaggle/Colab before the kernel priorities are final.
- `.venv` has the CPU build of torch (`2.15.0+cpu`); `requirements.txt` pins `torch==2.15.0`. Jupyter and matplotlib are in `.venv` but nothing imports them, so they are not listed.
- Student has not yet answered the LEARN.md questions for entries 1 to 14.

**Next goal:** step 7, CUDA kernel 1: fused LayerNorm v0 (naive) in `kernels/`, with a pytest test against `model/layernorm` and a Kaggle/Colab build-and-test script.
## Session 6 (2026-12-05)
**Done**
- Step 7, LayerNorm v0 written and run on Kaggle (Tesla T4): `kernels/layernorm_v0.cu`, `kernels/build.py`, `tests/test_layernorm_kernel.py`, `bench/bench_layernorm.py`, `kaggle/run_tests.py`, LEARN entry 15.
- Kaggle result: builds, 15/15 tests pass, max abs diff vs `F.layer_norm` 1.19e-06.
- Benchmark (`bench/results/layernorm_bench_t4_v0.csv`): v0 is about 3.6x faster than our unfused LayerNorm at 8192 and 32768 rows (2.7x at 1024, 5.8x at 128), but 1.1 to 1.5x SLOWER than `F.layer_norm` at every size. Effective bandwidth about 175 GB/s vs about 220 GB/s for PyTorch (T4 peak about 320).
- Local: 111 passed, 15 skipped (GPU tests skip without CUDA).

**Broken / open**
- v0 loses to `F.layer_norm`. Hypothesis (unverified until v1 is measured): thread 0's serial final reduction. Other possible causes (three global-memory passes, block shape) are not ruled out.
- Kaggle numbers are from one session on one GPU; no run-to-run comparison across sessions yet.
- Student has not yet answered the LEARN.md questions for entries 1 to 15.

**Also written this session:** v1 (`kernels/layernorm_v1.cu`, warp-shuffle reductions, v0 untouched), `tests/test_layernorm_v1_kernel.py`, benchmark and Kaggle runner extended to v1, LEARN entry 16. Local: 111 passed, 35 skipped. **v1 compiles and `tests/test_layernorm_v1_kernel.py` passes on the Kaggle T4 (20 passed in 2.25 s). The v1 benchmark numbers are not recorded yet.** Kaggle runner no longer installs the numpy pin.

**Next goal:** run v1 on Kaggle (`bench/results/layernorm_bench_t4_v0_v1.csv`); compare v1 with v0 and `F.layer_norm`; that decides whether the serial-reduction hypothesis holds.
## Session 7 (2026-12-05)
**Done**
- Recorded that LayerNorm v1's tests pass on the Kaggle T4 (20 passed in 2.25 s).
- `kaggle/run_tests.py` now runs EVERY `tests/test_*_kernel.py` found on disk and fails loudly if a file ran no passing tests or any test was skipped (checked from the pytest junit XML), and requires every `bench/bench_*.py` to be registered in `BENCHES`. Checker tested locally on both the failing and passing paths.
- Step 8, attention v0 written: `kernels/attention_v0.cu` (naive, one block per (b, h, query row), shared-memory score row, max-subtracted softmax, warp-shuffle reductions), `attention_v0` in `kernels/build.py`, `tests/test_attention_v0_kernel.py` (13 tests, tolerance 1e-4), `bench/bench_attention.py` (v0 vs unfused PyTorch vs SDPA default and each forced backend, with peak memory, writes a backend meta file), LEARN entry 17.
- Local: 111 passed, 48 skipped (GPU tests skip without CUDA).
- Caught a bad test before it ran: scaling q,k by 6 for the large-score test made PyTorch's own float32 differ from float64 by 2.5e-4. Replaced with a shifted-scores case (scores about 76 to 125, CPU float32 error about 3e-5).

**Broken / open**
- **Not done from the earlier request:** the v0+v1 LayerNorm benchmark CSV (`layernorm_bench_t4_v0_v1.csv`) and the real v1 numbers in LEARN/LOG are still missing; waiting for the CSV to be resent.
- **`attention_v0.cu` has never been compiled or run** (no nvcc/GPU here). It may fail to build or fail tests. No attention numbers exist; which SDPA backend runs on the T4 is not yet known.
- Risk: the 1e-4 tolerance on the large-score test and on T = 8192 is untested on a GPU.
- Student has not yet answered the LEARN.md questions for entries 1 to 17.

**Next goal:** run the new Kaggle script, record the attention v0 results and SDPA backend honestly, then attention v1 (tiled K/V reuse).
## Session 8 (2026-12-06)
**Done**
- Saved the Kaggle T4 benchmark results (torch 2.11.0+cu130, nvcc 13.0): `bench/results/layernorm_bench_t4_v0_v1.csv`, `attention_bench_t4_v0.csv`, `attention_bench_t4_v0.meta.json`.
- LayerNorm, measured: v1 is about 12 to 13% faster than v0 at 8192 and 32768 rows (about 190 to 196 vs 168 to 175 GB/s across Kaggle runs), still about 9 to 19% slower than `F.layer_norm` (three runs, see session 9), and about 4x faster than our unfused LayerNorm. **The remaining gap to `F.layer_norm` is unexplained** (candidates, none measured: multiple global reads of the row, no `float4` loads, block shape). The 1024-row numbers are NOT reliable (`F.layer_norm` at 1024 rows: 0.041, 0.048, 0.033 ms in three runs).
- Attention v0 (B=4, H=12, Dh=64), measured: about 5.2x slower than our unfused PyTorch attention and 16x to 23x slower than SDPA at T = 256 to 1024 (T = 1024: v0 54.9 ms, unfused 10.6 ms, SDPA 2.41 ms). Time grows about 4x per doubling of T. Peak extra memory at T = 1024: v0 12 MB, SDPA 12 MB, unfused 397 MB (about 33x more than v0), so the fused kernel avoids the `(B, H, T, T)` matrix even though it is slow. The T = 128 `cuda_v0` timing is unstable (median 2.32, min 0.94, max 2.50 ms) and is not quoted.
- **SDPA on the T4 is not FlashAttention.** FlashAttention (needs sm80+) and cuDNN attention are unavailable on sm75; the default `F.scaled_dot_product_attention` ran PyTorch's CUTLASS memory-efficient kernel (`fmha_cutlassF_f32_aligned_64x64_rf_sm75`).
- v0's slowness causes (K/V re-read per query row, one row per block) are hypotheses until v1 is measured.- **Runner bug found and fixed.** The Kaggle output that ended after the LayerNorm CSV came from the runner itself, not from Kaggle truncating: the running `run_tests.py` had already been loaded into memory when its own `git pull` replaced the file, so it ran its OLD step list (only the two LayerNorm test files and the LayerNorm benchmark, per commit `fcf9a51`) and exited 0. This is the most likely cause (it matches that version's code exactly), not something I observed on Kaggle. The runner now restarts itself after a pull that changed anything; every step prints START/END with its outcome; the first failure stops with a non-zero exit; the last line is always `ALL STEPS PASSED` or `FAILED: <step>`; every CSV it wrote is printed at the end. Results are written to a directory outside the repo, so a later pull cannot collide with a generated file. Logic tested locally against real git repos (restart once, no restart loop, failing step, all-skipped detection); the restart itself uses `os.execve`, which I could only exercise on Windows via a mock, not on Kaggle's Linux.
- `bench/bench_attention.py`: SDPA UserWarnings are silenced only around the backend probe calls; the backend meta.json is unchanged.
- Step 8, attention v1 written (not run): `kernels/attention_v1.cu` (8 query rows per block, K/V streamed in 32-key tiles through shared memory, exact softmax with the score rows in shared memory, causal tile skipping), `attention_v1` in `kernels/build.py`, `tests/test_attention_v1_kernel.py`, `bench/bench_attention.py` extended to v1 (writes `attention_bench_t4_v0_v1.csv`), LEARN entry 18. v0 and `model/attention.py` are untouched.
- v1's maximum T is **1200** (shared memory); T = 1024 needs 43,136 B of the 48 KB. Analytical estimate (requests, not measured): v1 requests about 7.8x fewer K/V floats than v0 at T = 1024, but is worse for the first rows.
- Local: 111 passed, 69 skipped (GPU tests skip without CUDA).

**Broken / open**
- **`attention_v1.cu` has never been compiled or run** (no nvcc/GPU here); no v1 numbers exist. It may fail to build or fail tests. Untested risks: 1e-4 tolerance on the T = 1200 and large-score tests; whether the dynamic shared memory request at T = 1200 (48,768 B) launches without an opt-in on the T4.
- The cause of v1 LayerNorm's remaining gap to `F.layer_norm`, and of attention v0's slowness, are still hypotheses.
- LayerNorm 1024-row and attention v0 T = 128 timings are unreliable and not quoted.
- Student has not yet answered the LEARN.md questions for entries 1 to 18.

**Next goal:** run the new runner on Kaggle, record attention v0/v1 results and compare v1 with v0, unfused PyTorch and the CUTLASS SDPA; do not start v2 before that.
## Session 9 (2026-12-06)
**Done**
- The one-cell runner works end to end on Kaggle: every step ran, last line `ALL STEPS PASSED`, results in `/kaggle/working/gpt-cuda-results/`. 69 GPU tests passed on the T4: attention v0 13, attention v1 21, LayerNorm v0 15, LayerNorm v1 20.
- Saved: `layernorm_bench_t4_v0_v1_rerun.csv` (second independent run), `attention_bench_t4_v0_v1.csv`, `attention_bench_t4_v0_v1.meta.json` (backend probe identical to the v0 run).
- Attention v1 measured (T4, B=4, H=12, Dh=64, fp32): 5.4x to 6.1x faster than v0 at T = 256 to 1024; only 1.04x to 1.16x faster than our unfused PyTorch (parity at T = 1024: 10.31 vs 10.71 ms) but 12 MB peak extra memory vs 397 MB; still 2.5x (T=128), 2.7x (256), 3.2x (512), 4.05x (1024) slower than PyTorch's CUTLASS memory-efficient SDPA (not FlashAttention, unavailable on sm75), and the gap grows with T. Causes of the remaining gap are NOT measured (hypotheses: repeated passes over score rows in shared memory, one warp per row without register blocking, no online softmax, low occupancy). v1 supports only T <= 1200; the 48,768-byte launch at that limit worked without an opt-in.
- Attention v0 at T = 128 is unreliable (median 2.32 ms in one run, 1.34 ms in another). T = 256 to 1024 reproduced within about 1.5%.
- LayerNorm across three runs: v1 vs `F.layer_norm` at 8192 and 32768 rows was 1.16x/1.10x, 1.12x/1.09x and 1.19x/1.17x slower, so about 9 to 19% slower; `F.layer_norm` itself varied about 6% between runs at 32768 rows (0.932, 0.962, 0.904 ms). The v1 gain over v0 was steady at about 12%. The remaining gap is unexplained.- Attention v2 written (not run on a GPU): `kernels/attention_v2.cu` (online softmax; 64 query rows per block, 32-key tiles, 16 x 16 threads each with a 4 x 2 score patch and a 4 x 4 output patch; 41,600 B static shared memory; no T limit from shared memory), `attention_v2` in `kernels/build.py` (the Kaggle build log will print register/shared-memory use via `ptxas -v`), `tests/test_attention_v2_kernel.py` (26 tests incl. T = 2048, 4096, v2 vs v1, and two online-softmax rescale cases), `bench/bench_attention.py` extended to v2 and T = 128 to 4096 (v1 recorded as n/a above T = 1200, OOM recorded instead of crashing; writes `attention_bench_t4_v0_v1_v2.csv`), runner updated, LEARN entry 19.
- The kernel's algorithm and index math were checked with a literal CPU transliteration (max error vs float64 about 4e-7; rescale cases 5e-6 to 8e-6). This does not test CUDA syntax, races or performance.
- Local: 111 passed, 95 skipped (GPU tests skip without CUDA). The runner discovers the new test file by glob (verified locally).

**Broken / open**
- **`attention_v2.cu` has never been compiled or run on a GPU**: it may fail to build, fail tests, or be slower than v1. No v2 numbers exist. Register count and occupancy are unknown until the Kaggle build log shows `ptxas -v`.
- Untested risks on GPU: the 1e-4 tolerance at T = 4096 (128 rescalings), `float4` alignment assumptions, whether the unfused PyTorch version OOMs at T = 4096.
- v1's remaining gap to SDPA, LayerNorm v1's gap to `F.layer_norm`: still unexplained hypotheses.
- Student has not yet answered the LEARN.md questions for entries 1 to 19.

**Next goal:** run the runner on Kaggle; record attention v2 results (and `ptxas` numbers) honestly against v1, unfused PyTorch and the CUTLASS SDPA. Do not start step 9 (wiring into the model) until the results are in.
## Session 10 (2026-12-06)
**Done**
- Attention v2 built on the first Kaggle attempt and passed all 26 tests (94 kernel tests in total: attention v0 13, v1 21, v2 26; LayerNorm v0 15, v1 20). `ptxas`: **191 registers per thread, 0 bytes spill, 41,600 bytes shared memory** (my 60 to 80 register estimate was far off).
- Saved `layernorm_bench_t4_v0_v1_rerun2.csv`, `attention_bench_t4_v0_v1_v2.csv` and its `.meta.json` (backend probe identical for all T).
- Attention on the T4 (B=4, H=12, Dh=64, fp32), measured: v2 is 1.8x, 2.3x, 2.9x, 3.6x faster than v1 at T = 128, 256, 512, 1024; about 20x to 22x faster than v0 at T = 1024 to 4096; 2.3x to 4.2x faster than our unfused PyTorch (T = 1024: 2.74 vs 10.50 ms; T = 4096: 42.8 vs 180.0 ms); but **1.12x to 1.16x SLOWER than PyTorch's CUTLASS memory-efficient SDPA at every T** (T = 1024: 2.74 vs 2.38 ms; T = 4096: 42.8 vs 37.1 ms). The flat ratio suggests a constant-factor gap, cause NOT measured. Time grows 3.8x to 4.1x per doubling of T (quadratic). Memory at T = 4096: 48 MB vs 6,208 MB unfused (129x less); v1 cannot run above T = 1200.
- The SDPA baseline is a float32 CUDA-core kernel (not FlashAttention); no fp16 or tensor-core path was tested.
- Hypothesis (not measured): 191 registers x 256 threads and 41.6 KB shared memory per block probably allow one resident block per SM, i.e. low occupancy. Nsight Compute would confirm.
- LayerNorm, fourth run: v1 was 1.17x and 1.19x slower than `F.layer_norm` at 8192 and 32768 rows, 1.13x faster than v0. Across four runs the v1-vs-`F.layer_norm` gap ranged 1.09x to 1.19x ("about 9 to 19% slower"); `F.layer_norm` itself varied about 14% between runs at 32768 rows (0.932, 0.962, 0.904, 0.841 ms), so precise gaps are not quoted.
- Attention v0 at T = 128 was unstable again (median 2.50 ms, min 1.00 ms): that row stays unreliable.- Step 9 written (not run on a GPU): `model/fast.py` (CudaLayerNorm v1 and CudaMultiHeadAttention v2 by in-place class swap; same parameter names and state_dict keys; falls back to PyTorch for CPU, other dtypes, head size != 64, return_weights; clear errors for autograd and training dropout on the kernel path; `use_cuda_kernels(model, layernorm, attention)` and `use_baseline(model)`), `tests/test_model_fast_kernel.py` (10 CPU tests pass locally, 29 GPU tests), `bench/bench_model.py` (forward latency/memory for baseline, layernorm-only, attention-only, both at B = 1, 4 and T = 128, 512, 1024; greedy generation of 64 tokens), `bench/profile_gpu.py` (GPU time shares by operation type + Amdahl bound; replaces the CPU profile for kernel prioritization), runner updated (weights download as a hard step; new scripts registered), LEARN entry 20.
- Prior estimate written down BEFORE the GPU profile (LEARN entry 20): attention core about 24 to 32% of the forward time, LayerNorm about 3%, Amdahl bound about 1.35x to 1.54x, predicted end-to-end speedup about 1.24x to 1.35x with the measured kernel speedups. It rests on an ASSUMED 3 to 5 TFLOP/s fp32 GEMM rate and a rough guess for GELU/other. Expect a modest end-to-end gain: the model is mostly Linear layers.
- Local: 121 passed, 124 skipped (GPU tests skip without CUDA).

**Broken / open**
- **Nothing in step 9 has run on a GPU.** `model/fast.py`'s kernel path, the GPU tests, `bench_model.py` and `profile_gpu.py` may fail on Kaggle. Untested: the 1e-3 logits tolerance, whether greedy generation with real weights gives identical tokens (a near-tie could flip one), the profiler attribution (script raises if no CUDA time can be attributed; it prints the attribution coverage).
- Attention v2 is 1.12x to 1.16x slower than the CUTLASS SDPA and LayerNorm v1 is about 9 to 19% slower than `F.layer_norm`; causes unmeasured. The model uses our kernels, not those.
- Student has not yet answered the LEARN.md questions for entries 1 to 20.

**Next goal:** run the runner on Kaggle; record the GPU profile, the Amdahl bound and the measured end-to-end speedups honestly (including if the gain is small). README comes after that.
## Session 11 (2026-12-06): step 9 measured on a Tesla T4
- Kaggle run of commit 2a08b0e: ALL STEPS PASSED, 134 GPU kernel tests (13 + 21 + 26 + 15 + 20 + 39). Results saved: `layernorm_bench_t4_v0_v1_rerun3.csv`, `attention_bench_t4_v0_v1_v2_rerun.csv`, `model_bench_t4.csv`, `profile_gpu_t4.csv` and `.meta.json`. The attention rerun has no meta.json: the SDPA backend report was identical at every T to `attention_bench_t4_v0_v1_v2.meta.json` (FLASH_ATTENTION and CUDNN_ATTENTION unavailable, EFFICIENT_ATTENTION ok, default kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm75`).
- End to end at B = 4, T = 1024: 448.6 ms baseline, 350.9 ms with both kernels = 1.278x (LayerNorm-only 1.026x, attention-only 1.251x). Inside the prior 1.24x to 1.35x range, below the profile-based 1.357x. Max logit difference 3.05e-4; greedy tokens identical.
- Cross-checks: attention saving 89.9 ms vs 93.1 ms expected from microbenchmarks (-3.4%); LayerNorm saving 11.3 ms vs 10.3 ms expected (+9.3%, rough interpolation). A figure of about 14 ms in an earlier note did not check out; it was the entry-20 prior.
- Where we lose: v2 is 1.12x to 1.16x slower than the CUTLASS SDPA at every T; LayerNorm v1 about 15% below `F.layer_norm` in bandwidth at 8192 and 32768 rows. Causes unmeasured.
- **Open (unresolved):** the GPU profile attributes 516.5 ms (all-kernel 928.9 ms) per forward against 448.6 ms wall time, and counts `scope:` ranges as kernels, so profile shares and the Amdahl numbers are approximate. The generation gain (1.46x, prompt 4, no KV cache) vs 1.09x for one forward is an untested launch-overhead hypothesis. See LEARN entry 21.

**Next goal:** after the README, fix the profile attribution in `bench/profile_gpu.py` (exclude `scope:` ranges, compare with wall time) and re-run it on Kaggle.