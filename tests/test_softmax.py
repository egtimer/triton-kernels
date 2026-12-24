"""Softmax: the reference against known properties, and the Triton kernel against
torch.softmax. The kernel tests skip when no CUDA device is present."""

from __future__ import annotations

import pytest
import torch

from triton_kernels.softmax import HAVE_TRITON, softmax, softmax_reference

have_kernel = pytest.mark.skipif(
    not (HAVE_TRITON and torch.cuda.is_available()), reason="needs Triton and a CUDA device"
)


# --- the reference, on CPU -------------------------------------------------


def test_reference_rows_sum_to_one():
    x = torch.randn(16, 128)
    out = softmax_reference(x)
    assert torch.allclose(out.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert (out >= 0).all()


def test_reference_is_shift_invariant():
    x = torch.randn(4, 64)
    shifted = softmax_reference(x + 10.0)
    assert torch.allclose(softmax_reference(x), shifted, atol=1e-5)


def test_reference_handles_large_values_without_overflow():
    x = torch.tensor([[1000.0, 1001.0, 1002.0]])
    out = softmax_reference(x)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_dispatch_on_cpu_uses_reference():
    x = torch.randn(8, 100)
    assert torch.allclose(softmax(x), softmax_reference(x), atol=1e-6)


# --- the kernel, on GPU ----------------------------------------------------


@have_kernel
@pytest.mark.parametrize("rows", [1, 33, 512])
@pytest.mark.parametrize("n_cols", [64, 1024, 4096, 5000])
def test_triton_matches_reference_fp32(rows: int, n_cols: int):
    x = torch.randn(rows, n_cols, device="cuda")
    out = softmax(x)
    ref = softmax_reference(x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@have_kernel
def test_triton_matches_reference_fp16():
    x = torch.randn(256, 2048, device="cuda", dtype=torch.float16)
    out = softmax(x)
    ref = softmax_reference(x)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


@have_kernel
def test_triton_stable_on_large_values():
    x = torch.full((8, 512), 1e4, device="cuda")
    x[:, 0] += 1.0
    out = softmax(x)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.sum(dim=-1), torch.ones(8, device="cuda"), atol=1e-4)


@have_kernel
def test_triton_preserves_shape_and_dtype():
    x = torch.randn(2, 3, 512, device="cuda", dtype=torch.bfloat16)
    out = softmax(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
