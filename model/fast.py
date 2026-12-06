"""Inference-only CUDA kernels wired into the GPT-2 model (step 9).

    from model.fast import use_cuda_kernels, use_baseline
    use_cuda_kernels(model)                     # LayerNorm v1 kernel + attention v2 kernel
    use_cuda_kernels(model, attention=False)    # ablation: LayerNorm kernel only
    use_baseline(model)                         # switch everything back to plain PyTorch

HOW CONVERSION WORKS. The classes below SUBCLASS the baseline classes (model.layers.LayerNorm,
model.attention.MultiHeadAttention) and add no attributes. `use_cuda_kernels` changes each
matching module's `__class__` in place. The module keeps the very same Parameter objects, the
same child modules and the same attribute names, so `state_dict()` is identical before and
after (same keys, same tensors) and the same GPT-2 weights load unchanged. The baseline
classes in model/ are not modified; the baseline stays the default.

WHEN A KERNEL IS USED (otherwise the baseline PyTorch code runs, silently, same results):
  * CudaLayerNorm: the input and the parameters are float32 CUDA tensors on one device.
    Any leading shape, any last dimension.
  * CudaMultiHeadAttention: the input is a float32 CUDA tensor of shape (B, T, d_in), the
    parameters are float32 on the same device, head_dim == 64, B * num_heads <= 65535, and
    return_weights is False (the kernel never materializes the attention matrix).
  * CPU tensors, float16/float64, other head sizes, or return_weights=True use the baseline.

LIMITS (inference only). The kernels have no backward pass and no dropout, so on the kernel
path a clear RuntimeError is raised if autograd would need gradients (grad mode on and the
input or any parameter has requires_grad=True) or if the module is in training mode with
dropout > 0. Use `torch.no_grad()` / `torch.inference_mode()` (model.generate does) or switch
back with `use_baseline(model)` for training. On the baseline fallback paths autograd and
dropout work exactly as before.
"""

import torch
from torch import nn

from model.attention import MultiHeadAttention
from model.layers import LayerNorm

_ATTENTION_HEAD_DIM = 64  # the only head size attention_v2.cu supports (GPT-2 small)
_MAX_GRID_Y = 65535  # attention_v2.cu launches one grid row per (batch, head)


def check_inference_only(what: str, tensors, module: nn.Module, dropout_p: float = 0.0) -> None:
    """Raise a clear error if the forward-only kernels would be used where gradients or
    dropout are needed. `tensors` are the module's inputs."""
    if torch.is_grad_enabled():
        needs_grad = any(t.requires_grad for t in tensors) or any(p.requires_grad for p in module.parameters())
        if needs_grad:
            raise RuntimeError(
                f"{what}: the CUDA kernels are forward-only (no backward pass), but autograd needs "
                "gradients here (grad mode is on and an input or parameter has requires_grad=True). "
                "Wrap the call in torch.no_grad() or torch.inference_mode(), or call "
                "model.fast.use_baseline(model) to train with the PyTorch implementation."
            )
    if module.training and dropout_p > 0:
        raise RuntimeError(
            f"{what}: the CUDA kernels have no dropout, but the module is in training mode with "
            f"dropout={dropout_p}. Call model.eval(), or use_baseline(model) for training."
        )


class CudaLayerNorm(LayerNorm):
    """model.layers.LayerNorm with the forward pass done by the v1 (warp-shuffle) CUDA kernel
    when applicable (see the module docstring). Same parameters: `scale`, `shift`."""

    def _kernel_applies(self, x: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and x.dtype == torch.float32
            and x.dim() >= 1
            and self.scale.is_cuda
            and self.scale.dtype == torch.float32
            and self.scale.device == x.device
            and self.shift.device == x.device
            and self.shift.dtype == torch.float32
            and x.shape[-1] == self.scale.numel()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._kernel_applies(x):
            return super().forward(x)  # baseline PyTorch implementation
        check_inference_only("CudaLayerNorm", [x], self)
        from kernels.build import layernorm_v1  # compiles the extension on first use

        return layernorm_v1(x, self.scale, self.shift, self.eps)


class CudaMultiHeadAttention(MultiHeadAttention):
    """model.attention.MultiHeadAttention whose core (scores, causal mask, softmax, weights @ V)
    is the v2 (online softmax) CUDA kernel when applicable. The four Linear layers are
    unchanged PyTorch (`W_query`, `W_key`, `W_value`, `out_proj`), so parameter names and
    state_dict keys are identical to the baseline."""

    def _kernel_applies(self, x: torch.Tensor, return_weights: bool) -> bool:
        params = (self.W_query.weight, self.W_key.weight, self.W_value.weight, self.out_proj.weight)
        return (
            not return_weights
            and x.is_cuda
            and x.dtype == torch.float32
            and x.dim() == 3
            and self.head_dim == _ATTENTION_HEAD_DIM
            and x.shape[0] * self.num_heads <= _MAX_GRID_Y
            and all(p.is_cuda and p.dtype == torch.float32 and p.device == x.device for p in params)
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        if not self._kernel_applies(x, return_weights):
            return super().forward(x, return_weights)  # baseline PyTorch implementation
        check_inference_only("CudaMultiHeadAttention", [x], self, dropout_p=self.dropout.p)
        from kernels.build import attention_v2  # compiles the extension on first use

        B, T, _ = x.shape
        # Projections stay in PyTorch. The kernel wants contiguous (B, H, T, 64), and
        # _split_heads returns a transposed view, so .contiguous() copies (a real cost,
        # counted in the benchmarks).
        q = self._split_heads(self.W_query(x)).contiguous()  # (B, H, T, 64)
        k = self._split_heads(self.W_key(x)).contiguous()
        v = self._split_heads(self.W_value(x)).contiguous()
        ctx = attention_v2(q, k, v)  # (B, H, T, 64): softmax(q k^T / 8 + causal mask) v
        ctx = ctx.transpose(1, 2).reshape(B, T, self.d_out)  # merge heads, as in the baseline
        return self.out_proj(ctx)


def use_cuda_kernels(model: nn.Module, layernorm: bool = True, attention: bool = True) -> nn.Module:
    """Swap the model's LayerNorm and/or MultiHeadAttention modules for the kernel-backed
    versions, IN PLACE, and return the same model. Safe to call on a CPU model (the modules
    then fall back to PyTorch) and idempotent. The parts are independent, so
    use_cuda_kernels(model, attention=False) is the LayerNorm-only ablation. To change the
    set of converted parts, call use_baseline(model) first."""
    for module in model.modules():
        if layernorm and type(module) is LayerNorm:
            module.__class__ = CudaLayerNorm
        elif attention and type(module) is MultiHeadAttention:
            module.__class__ = CudaMultiHeadAttention
    return model


def use_baseline(model: nn.Module) -> nn.Module:
    """Undo use_cuda_kernels: every converted module goes back to the plain PyTorch class."""
    for module in model.modules():
        if type(module) is CudaLayerNorm:
            module.__class__ = LayerNorm
        elif type(module) is CudaMultiHeadAttention:
            module.__class__ = MultiHeadAttention
    return model
