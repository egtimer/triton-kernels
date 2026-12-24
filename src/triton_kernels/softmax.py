"""Fused, numerically stable softmax forward in Triton, with a PyTorch reference.

Row-wise softmax is the other per-row reduction that shows up all over a
transformer (attention scores, output logits). The eager version subtracts the
row max, exponentiates, sums and divides as separate passes over the row; the
fused kernel reads the row into SRAM once, does the max, the exp, the sum and the
divide there, and writes it back.

`softmax_reference` is `torch.softmax` over the last dimension, the oracle the
tests compare against. `softmax_triton` is the fused kernel and needs CUDA.
`softmax` dispatches between them.
"""

from __future__ import annotations

import torch

try:  # Triton needs a GPU toolchain; keep the reference usable without it.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only on machines without Triton
    HAVE_TRITON = False


def softmax_reference(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softmax over the last dimension (same shape/dtype as x)."""
    return torch.softmax(x, dim=-1)


if HAVE_TRITON:

    @triton.jit
    def _softmax_fwd_kernel(
        x_ptr,
        y_ptr,
        row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_row = x_ptr + row * row_stride
        y_row = y_ptr + row * row_stride
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        # Masked lanes load -inf so they drop out of both the max and the sum.
        x = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        den = tl.sum(num, axis=0)
        y = num / den
        tl.store(y_row + cols, y.to(y_row.dtype.element_ty), mask=mask)

    def _num_warps(block_size: int) -> int:
        if block_size >= 8192:
            return 16
        if block_size >= 2048:
            return 8
        if block_size >= 512:
            return 4
        return 2

    def softmax_triton(x: torch.Tensor) -> torch.Tensor:
        """Fused softmax forward on the GPU. One Triton program per row."""
        if not x.is_cuda:
            raise ValueError("softmax_triton needs a CUDA tensor; use softmax() to dispatch")

        n_cols = x.shape[-1]
        x2d = x.reshape(-1, n_cols).contiguous()
        y = torch.empty_like(x2d)

        block_size = triton.next_power_of_2(n_cols)
        _softmax_fwd_kernel[(x2d.shape[0],)](
            x2d,
            y,
            x2d.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )
        return y.reshape(x.shape)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim: fused Triton kernel on CUDA, reference elsewhere."""
    if HAVE_TRITON and x.is_cuda:
        return softmax_triton(x)
    return softmax_reference(x)
