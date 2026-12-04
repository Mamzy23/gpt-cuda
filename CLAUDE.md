# Project: GPT-2 from scratch + hand-written CUDA kernels

## Goal
Build a GPT-2 (124M) in PyTorch, then speed up part of it with custom CUDA kernels.
I am a CS student. I will study this code AFTER it is built, so it must be clear,
well-commented and well-tested. I need to be able to explain every line in an interview.

## Environment
- Windows, PowerShell, Python venv in .venv. No NVIDIA GPU locally (CPU only).
- CUDA kernels are written locally but compiled and tested on Kaggle/Colab.
  Provide a notebook or script that clones the repo, builds the extension and runs the tests.
- Reference implementation: reference/ (rasbt/LLMs-from-scratch). Read it for correctness checks.
  Do not copy it. Write our own version in model/ and compare outputs against it.

## Repo layout
- model/    tokenizer, dataloader, attention, GPT model, weight loading, generation
- kernels/  CUDA sources (.cu), C++ bindings, setup/build files
- tests/    pytest tests (correctness against PyTorch or the reference)
- bench/    benchmark scripts and results (CSV and plots)
- LOG.md    session log
- LEARN.md  study guide (see below)

## Scope, in this order (do not add extras without asking)
1. Tokenizer (BPE via tiktoken) and sliding-window dataloader
2. Token and positional embeddings
3. Self-attention, causal mask, multi-head attention (pure PyTorch)
4. Full GPT-2 model (LayerNorm, GELU feed-forward, residuals)
5. Load OpenAI GPT-2 weights and generate text. Output must match the reference.
6. Profile the model on CPU to find the slowest operations
7. CUDA kernel 1: fused LayerNorm (versions v0 naive, v1 warp-shuffle reduction)
8. CUDA kernel 2: attention forward pass (v0 naive, v1 tiled, v2 online softmax / FlashAttention-style)
9. Wire the kernels into the model via torch.utils.cpp_extension
10. Benchmark report in README: vs naive PyTorch and vs F.scaled_dot_product_attention
Stretch only if asked: backward pass, RoPE/RMSNorm/GQA upgrades, tensor cores.

## How to work
- Build components in small steps. One component per commit, with a clear message.
- Every component needs a pytest test comparing it to the reference or to PyTorch,
  with a stated tolerance. Run the tests before committing and show me the result.
- Keep code simple. Prefer readable over clever. Comment the WHY, not the obvious.
- Keep every kernel version (v0, v1, v2...) in the repo. Do not overwrite old versions.
- Do not claim a speedup without benchmark numbers. Report honestly, including where we lose.
- If something fails or you are unsure, say so. Do not hide errors or fake results.

## Study guide (LEARN.md)
After each component, add an entry to LEARN.md containing:
- What it does, in plain words
- Why it is designed this way
- The shapes of the key tensors (for model code)
- 3 questions I should be able to answer
- One "break it on purpose" experiment (e.g. remove the causal mask)
When I say "quiz me on X", ask 5 questions about X, one at a time, and wait for my answers.

## Session habits
- At the end of each session, update LOG.md: what was done, what is broken, and the single goal for next time.
- Keep the final answer of each session short.
