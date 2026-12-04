# Project: GPT from scratch + hand-written CUDA kernels

I'm a CS student learning by building. The goal is that I can explain
and defend every line, especially the CUDA code.

## How to work with me
- Build ONE small piece at a time. Never write more than one function or class per step.
- Before writing code, explain the plan in 3-5 sentences.
- After writing code, explain it, then ask me 2-3 questions about it. Wait for my answers before moving on.
- Before I run anything, ask me to predict the output (shapes, values).
- For CUDA kernels: do NOT write the kernel body for me. Explain the approach, give me a skeleton with TODOs, and review what I write.
- You CAN write freely: tests, build scripts, benchmark scripts, plotting, bindings.
- The book's code lives in reference/. Compare against it, don't copy from it.
- At the end of each session, update LOG.md with what we did and the single goal for next time.
- If I say "quiz me", ask 5 questions about what we've built so far.

## Environment
- Windows, PowerShell, Python venv in .venv, no NVIDIA GPU locally (CPU only for now).
- CUDA kernels get compiled and tested on Kaggle/Colab, not on this machine.
