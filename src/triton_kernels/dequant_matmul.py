"""Weight-only int8 quantized matmul, fused in Triton, with a PyTorch reference.

This is the shape of a quantized LLM linear layer (W8A16): the weight is stored as
int8 with one fp scale per output column, the activations stay in fp16/bf16, and
the dequantization happens inside the matmul instead of materialising a full fp16
weight first. Storing the weight as int8 halves its memory and the bandwidth to
read it, which is what the matmul is bound by at inference-time batch sizes.

For per-column symmetric quantization the scale is constant along K, so it factors
out of the dot product:

    y[m, n] = sum_k x[m, k] * (w_q[k, n] * scale[n])
            = scale[n] * sum_k x[m, k] * w_q[k, n]

so the kernel accumulates the integer-weight matmul in fp32 and applies the scale
once at the end.

`quantize_weight_int8` and `dequant_matmul_reference` are plain PyTorch and run
anywhere; the reference is the oracle the tests use. `dequant_matmul_triton` is
the fused kernel and needs CUDA. `dequant_matmul` dispatches between them.
"""

from __future__ import annotations

import torch

try:  # Triton needs a GPU toolchain; keep the reference usable without it.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only on machines without Triton
    HAVE_TRITON = False


def quantize_weight_int8(
    weight: torch.Tensor, scale_dtype: torch.dtype = torch.float16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column symmetric int8 quantization of a (K, N) weight.

    Returns (w_q int8 (K, N), scale (N,)). `scale[n] = max_k |weight[k, n]| / 127`.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D (K, N), got shape {tuple(weight.shape)}")
    scale = weight.abs().amax(dim=0) / 127.0
    scale = scale.clamp(min=1e-8)
    w_q = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
    return w_q, scale.to(scale_dtype)


def dequant_matmul_reference(
    x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """y = x @ dequant(w_q, scale), computed in float32 and cast back to x's dtype.

    x: (M, K), w_q: (K, N) int8, scale: (N,). Returns (M, N) in x's dtype.
    """
    if x.shape[-1] != w_q.shape[0]:
        raise ValueError(f"x has K={x.shape[-1]}, w_q has K={w_q.shape[0]}")
    if scale.shape[-1] != w_q.shape[1]:
        raise ValueError(f"scale has N={scale.shape[-1]}, w_q has N={w_q.shape[1]}")
    weight = w_q.float() * scale.float()
    return (x.float() @ weight).to(x.dtype)


if HAVE_TRITON:

    @triton.jit
    def _wq_matmul_kernel(
        x_ptr,
        wq_ptr,
        scale_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wk,
        stride_wn,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # % M / % N keeps loads in bounds; the store mask drops the padding.
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        w_ptrs = wq_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_remaining = K - k * BLOCK_K
            x = tl.load(x_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
            wq = tl.load(w_ptrs, mask=offs_k[:, None] < k_remaining, other=0)
            acc += tl.dot(x, wq.to(x.dtype), out_dtype=tl.float32)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        scale = tl.load(scale_ptr + offs_n).to(tl.float32)
        acc = acc * scale[None, :]

        offs_ym = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_yn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        y_ptrs = y_ptr + stride_ym * offs_ym[:, None] + stride_yn * offs_yn[None, :]
        y_mask = (offs_ym[:, None] < M) & (offs_yn[None, :] < N)
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=y_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w)
            for bn in (64, 128, 256)
            for bk in (64, 128, 256)
            for w in (2, 4, 8)
        ],
        key=["N", "K"],
    )
    @triton.jit
    def _wq_gemv_kernel(
        x_ptr,
        wq_ptr,
        scale_ptr,
        y_ptr,
        N,
        K,
        stride_wk,
        stride_wn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One output row (M == 1). Each program owns BLOCK_N output columns and
        streams the int8 weight for them once, so it is bound by the weight bytes."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                wq_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0,
            ).to(tl.float32)
            acc += tl.sum(x[:, None] * w, axis=0)

        scale = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_n, (acc * scale).to(y_ptr.dtype.element_ty), mask=n_mask)

    def dequant_gemv_triton(
        x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Fused weight-only int8 matmul for a single row (decode-time GEMV)."""
        x1d = x.reshape(-1).contiguous()
        w_q = w_q.contiguous()
        scale = scale.contiguous()
        k = x1d.shape[0]
        n = w_q.shape[1]
        y = torch.empty((n,), device=x.device, dtype=x.dtype)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)  # noqa: E731
        _wq_gemv_kernel[grid](
            x1d, w_q, scale, y, n, k, w_q.stride(0), w_q.stride(1)
        )
        return y.reshape(1, n)

    def dequant_matmul_triton(
        x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Fused weight-only int8 matmul on the GPU."""
        if not (x.is_cuda and w_q.is_cuda and scale.is_cuda):
            raise ValueError("dequant_matmul_triton needs CUDA tensors; use dequant_matmul()")
        if x.shape[-1] != w_q.shape[0]:
            raise ValueError(f"x has K={x.shape[-1]}, w_q has K={w_q.shape[0]}")
        if scale.shape[-1] != w_q.shape[1]:
            raise ValueError(f"scale has N={scale.shape[-1]}, w_q has N={w_q.shape[1]}")

        x = x.contiguous()
        w_q = w_q.contiguous()
        scale = scale.contiguous()
        m, k = x.shape
        n = w_q.shape[1]
        y = torch.empty((m, n), device=x.device, dtype=x.dtype)

        grid = lambda meta: (  # noqa: E731
            triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
        )
        _wq_matmul_kernel[grid](
            x, w_q, scale, y,
            m, n, k,
            x.stride(0), x.stride(1),
            w_q.stride(0), w_q.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8,
            num_warps=4,
        )
        return y


def dequant_matmul(x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Weight-only int8 matmul: fused Triton kernel on CUDA, reference elsewhere.

    A single-row input (decode-time) is routed to the GEMV kernel, which is bound
    by the int8 weight bytes; everything else goes to the tiled matmul.
    """
    if HAVE_TRITON and x.is_cuda:
        if x.ndim == 2 and x.shape[0] == 1:
            return dequant_gemv_triton(x, w_q, scale)
        return dequant_matmul_triton(x, w_q, scale)
    return dequant_matmul_reference(x, w_q, scale)
