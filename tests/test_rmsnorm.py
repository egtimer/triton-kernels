"""RMSNorm: the reference against a hand-computed value, and the Triton kernel
against the reference. The kernel tests skip when no CUDA device is present."""

from __future__ import annotations

import pytest
import torch

from triton_kernels.rmsnorm import HAVE_TRITON, rmsnorm, rmsnorm_reference

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
have_kernel = pytest.mark.skipif(
    not (HAVE_TRITON and torch.cuda.is_available()), reason="needs Triton and a CUDA device"
)


# --- the reference, on CPU -------------------------------------------------


def test_reference_matches_manual_value():
    x = torch.tensor([[3.0, 4.0]])  # mean(x**2) = 12.5, rsqrt ~ 0.2828
    weight = torch.ones(2)
    out = rmsnorm_reference(x, weight, eps=0.0)
    expected = x / (12.5**0.5)
    assert torch.allclose(out, expected, atol=1e-6)


def test_reference_applies_weight():
    x = torch.randn(8, 16)
    w = torch.randn(16)
    unit = rmsnorm_reference(x, torch.ones(16))
    weighted = rmsnorm_reference(x, w)
    assert torch.allclose(weighted, unit * w, atol=1e-5)


def test_reference_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        rmsnorm_reference(torch.randn(4, 16), torch.randn(8))


def test_reference_rows_have_unit_rms_without_weight():
    x = torch.randn(32, 128)
    out = rmsnorm_reference(x, torch.ones(128), eps=1e-12)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones(32), atol=1e-3)


def test_dispatch_on_cpu_uses_reference():
    x = torch.randn(4, 64)
    w = torch.randn(64)
    assert torch.allclose(rmsnorm(x, w), rmsnorm_reference(x, w), atol=1e-6)


# --- the kernel, on GPU ----------------------------------------------------


@have_kernel
@pytest.mark.parametrize("rows", [1, 17, 256])
@pytest.mark.parametrize("n_cols", [64, 768, 4096, 5000])
def test_triton_matches_reference_fp32(rows: int, n_cols: int):
    x = torch.randn(rows, n_cols, device="cuda")
    w = torch.randn(n_cols, device="cuda")
    out = rmsnorm(x, w)
    ref = rmsnorm_reference(x, w)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


@have_kernel
def test_triton_matches_reference_fp16():
    x = torch.randn(128, 2048, device="cuda", dtype=torch.float16)
    w = torch.randn(2048, device="cuda", dtype=torch.float16)
    out = rmsnorm(x, w)
    ref = rmsnorm_reference(x, w)
    # fp16 I/O, fp32 math: compare with a tolerance that fits half precision.
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


@have_kernel
def test_triton_preserves_shape_and_dtype():
    x = torch.randn(2, 3, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    out = rmsnorm(x, w)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
