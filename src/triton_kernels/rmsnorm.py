"""Fused RMSNorm forward in Triton, with a PyTorch reference to check it against.

RMSNorm (Zhang & Sennrich, 2019) normalises each row by its root-mean-square and
scales by a learned weight, with no mean subtraction and no bias:

    y = x / sqrt(mean(x**2) + eps) * weight

It runs once per token in every transformer block, so a fused kernel that reads
the row once, reduces it, and writes the result in a single pass saves the memory
traffic an eager sequence of pointwise ops would pay.

`rmsnorm_reference` is plain PyTorch and runs anywhere; it is the oracle the tests
compare against. `rmsnorm_triton` is the fused kernel and needs a CUDA device.
`rmsnorm` dispatches to the kernel on CUDA tensors and to the reference otherwise.
"""

from __future__ import annotations

import torch

try:  # Triton needs a GPU toolchain; keep the reference usable without it.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only on machines without Triton
    HAVE_TRITON = False


def rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dimension, computed in float32 and cast back.

    x: (..., N), weight: (N,). Returns a tensor the same shape and dtype as x.
    """
    if weight.shape[-1] != x.shape[-1]:
        raise ValueError(f"weight has {weight.shape[-1]} elements, x has {x.shape[-1]} per row")
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return (normed * weight.float()).to(dtype)


if HAVE_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_row = x_ptr + row * row_stride
        y_row = y_ptr + row * row_stride
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(y_row + cols, y.to(y_row.dtype.element_ty), mask=mask)

    def _num_warps(block_size: int) -> int:
        if block_size >= 8192:
            return 16
        if block_size >= 2048:
            return 8
        if block_size >= 512:
            return 4
        return 2

    def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Fused RMSNorm forward on the GPU. One Triton program per row."""
        if not x.is_cuda or not weight.is_cuda:
            raise ValueError("rmsnorm_triton needs CUDA tensors; use rmsnorm() to dispatch")
        if weight.shape[-1] != x.shape[-1]:
            raise ValueError(f"weight has {weight.shape[-1]} elements, x has {x.shape[-1]} per row")

        n_cols = x.shape[-1]
        x2d = x.reshape(-1, n_cols).contiguous()
        weight = weight.contiguous()
        y = torch.empty_like(x2d)

        block_size = triton.next_power_of_2(n_cols)
        _rmsnorm_fwd_kernel[(x2d.shape[0],)](
            x2d,
            weight,
            y,
            x2d.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )
        return y.reshape(x.shape)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm that uses the fused Triton kernel on CUDA and the reference elsewhere."""
    if HAVE_TRITON and x.is_cuda:
        return rmsnorm_triton(x, weight, eps)
    return rmsnorm_reference(x, weight, eps)
