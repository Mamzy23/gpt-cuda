"""Build (JIT-compile) and load the CUDA extensions with torch.utils.cpp_extension.

    python kernels/build.py          # compile layernorm_v0 and v1, run a tiny smoke check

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


def _load(version: str):
    """Compile (first call; cached on disk afterwards) and return the extension module
    for kernels/layernorm_<version>.cu."""
    if version not in _cache:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available: the kernels can only be built on a GPU machine.")
        from torch.utils.cpp_extension import load  # imported late: needs a working toolchain

        _cache[version] = load(
            name=f"layernorm_{version}_ext",
            sources=[str(KERNELS_DIR / f"layernorm_{version}.cu")],
            extra_cuda_cflags=["-O3"],
            verbose=True,
        )
    return _cache[version]


def load_layernorm_v0():
    return _load("v0")


def load_layernorm_v1():
    return _load("v1")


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


if __name__ == "__main__":
    x = torch.randn(4, 16, 768, device="cuda")
    s, b = torch.ones(768, device="cuda"), torch.zeros(768, device="cuda")
    ref = torch.nn.functional.layer_norm(x, (768,), s, b, 1e-5)
    for name, fn in [("v0", layernorm_v0), ("v1", layernorm_v1)]:
        err = (fn(x, s, b) - ref).abs().max().item()
        print(f"{name} built OK, max abs diff vs F.layer_norm: {err:.2e}")
