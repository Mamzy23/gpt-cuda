"""Build (JIT-compile) and load the CUDA extensions with torch.utils.cpp_extension.

    python kernels/build.py          # compile layernorm v0/v1 and attention v0/v1/v2, run a tiny smoke check

Needs an NVIDIA GPU and nvcc, so it only works on Kaggle/Colab, not on the CPU-only
laptop. Importing this module is always safe (nothing is compiled at import time).
"""

import os
from pathlib import Path

import torch

KERNELS_DIR = Path(__file__).resolve().parent

# Compile only for the Kaggle Tesla T4 (compute capability 7.5). Without this, torch
# builds for every architecture it knows about, which is much slower to compile.
# setdefault: an explicit value in the environment (e.g. 8.0 for an A100) wins.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")

_cache = {}


def _load(stem: str, ptxas_info: bool = False):
    """Compile (first call; cached on disk afterwards) and return the extension module
    for kernels/<stem>.cu, e.g. "layernorm_v0". ptxas_info=True makes the build log show
    each kernel's register count, spills and shared memory (nvcc --ptxas-options=-v)."""
    if stem not in _cache:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available: the kernels can only be built on a GPU machine.")
        from torch.utils.cpp_extension import load  # imported late: needs a working toolchain

        _cache[stem] = load(
            name=f"{stem}_ext",
            sources=[str(KERNELS_DIR / f"{stem}.cu")],
            extra_cuda_cflags=["-O3"] + (["--ptxas-options=-v"] if ptxas_info else []),
            verbose=True,
        )
    return _cache[stem]


def load_layernorm_v0():
    return _load("layernorm_v0")


def load_layernorm_v1():
    return _load("layernorm_v1")


def _run(ext, x, scale, shift, eps):
    """The kernels work on a 2-D (rows, D) matrix, so flatten the leading dims
    (batch, tokens) into rows and restore the shape afterwards."""
    shape = x.shape
    out = ext.forward(x.reshape(-1, shape[-1]).contiguous(), scale.contiguous(), shift.contiguous(), eps)
    return out.reshape(shape)


def layernorm_v0(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last dim using the v0 (naive) kernel. x: (..., D) float32 CUDA tensor."""
    return _run(load_layernorm_v0(), x, scale, shift, eps)


def layernorm_v1(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last dim using the v1 (warp-shuffle) kernel. Same interface as v0."""
    return _run(load_layernorm_v1(), x, scale, shift, eps)


def load_attention_v0():
    return _load("attention_v0")


def attention_v0(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention core softmax(q k^T / sqrt(Dh) + mask) v with the v0 (naive) kernel.

    q, k, v: (B, H, T, 64) contiguous float32 CUDA tensors. Returns (B, H, T, 64).
    No silent copies: non-contiguous input is rejected by the extension with an error.
    """
    return load_attention_v0().forward(q, k, v)


def load_attention_v1():
    return _load("attention_v1")


def attention_v1(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention core with the v1 (tiled, exact softmax) kernel. Same interface as
    attention_v0; additionally T must be <= 1200 (shared-memory limit, see attention_v1.cu)."""
    return load_attention_v1().forward(q, k, v)


def load_attention_v2():
    return _load("attention_v2", ptxas_info=True)


def attention_v2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention core with the v2 (online softmax, register-blocked) kernel. Same interface
    as v0/v1, but with no sequence-length limit from shared memory."""
    return load_attention_v2().forward(q, k, v)


if __name__ == "__main__":
    x = torch.randn(4, 16, 768, device="cuda")
    s, b = torch.ones(768, device="cuda"), torch.zeros(768, device="cuda")
    ref = torch.nn.functional.layer_norm(x, (768,), s, b, 1e-5)
    for name, fn in [("v0", layernorm_v0), ("v1", layernorm_v1)]:
        err = (fn(x, s, b) - ref).abs().max().item()
        print(f"{name} built OK, max abs diff vs F.layer_norm: {err:.2e}")
    q, k, v = (torch.randn(2, 4, 100, 64, device="cuda") for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    for name, fn in [("attention_v0", attention_v0), ("attention_v1", attention_v1), ("attention_v2", attention_v2)]:
        print(f"{name} built OK, max abs diff vs SDPA: {(fn(q, k, v) - ref).abs().max().item():.2e}")
