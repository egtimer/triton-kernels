"""Weight-only int8 matmul: the quantizer and reference on CPU, the fused kernel
against the reference on GPU (skipped without CUDA)."""

from __future__ import annotations

import pytest
import torch

from triton_kernels.dequant_matmul import (
    HAVE_TRITON,
    dequant_matmul,
    dequant_matmul_reference,
    quantize_weight_int8,
)

have_kernel = pytest.mark.skipif(
    not (HAVE_TRITON and torch.cuda.is_available()), reason="needs Triton and a CUDA device"
)


# --- quantizer, on CPU -----------------------------------------------------


def test_quantize_shapes_and_dtype():
    w = torch.randn(256, 128)
    w_q, scale = quantize_weight_int8(w)
    assert w_q.shape == (256, 128)
    assert w_q.dtype == torch.int8
    assert scale.shape == (128,)
    assert (scale > 0).all()
    assert w_q.abs().max() <= 127


def test_quantize_roundtrip_is_close():
    w = torch.randn(512, 64)
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.float32)
    w_hat = w_q.float() * scale
    # Per-column symmetric int8: error is bounded by half a step (scale/2).
    assert (w - w_hat).abs().max() <= (scale.max() / 2 + 1e-6)


def test_quantize_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_weight_int8(torch.randn(4, 4, 4))


# --- reference, on CPU -----------------------------------------------------


def test_reference_matches_manual_matmul():
    x = torch.randn(3, 8)
    w = torch.randn(8, 5)
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.float32)
    expected = x @ (w_q.float() * scale)
    assert torch.allclose(dequant_matmul_reference(x, w_q, scale), expected, atol=1e-5)


def test_reference_approximates_full_precision_matmul():
    x = torch.randn(16, 256)
    w = torch.randn(256, 128)
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.float32)
    approx = dequant_matmul_reference(x, w_q, scale)
    exact = x @ w
    # Quantized weights, so expect closeness, not equality.
    assert torch.allclose(approx, exact, atol=0.5, rtol=0.05)


def test_reference_rejects_shape_mismatch():
    x = torch.randn(4, 8)
    w_q, scale = quantize_weight_int8(torch.randn(16, 5))
    with pytest.raises(ValueError):
        dequant_matmul_reference(x, w_q, scale)


def test_dispatch_on_cpu_uses_reference():
    x = torch.randn(4, 32)
    w_q, scale = quantize_weight_int8(torch.randn(32, 16))
    assert torch.allclose(
        dequant_matmul(x, w_q, scale), dequant_matmul_reference(x, w_q, scale), atol=1e-6
    )


def test_single_row_dispatch_on_cpu_matches_reference():
    x = torch.randn(1, 64)
    w_q, scale = quantize_weight_int8(torch.randn(64, 48))
    out = dequant_matmul(x, w_q, scale)
    assert out.shape == (1, 48)
    assert torch.allclose(out, dequant_matmul_reference(x, w_q, scale), atol=1e-6)


# --- fused kernel, on GPU --------------------------------------------------


@have_kernel
@pytest.mark.parametrize("m", [1, 8, 64, 129])
@pytest.mark.parametrize("k,n", [(256, 128), (768, 768), (4096, 4096), (1024, 500)])
def test_triton_matches_reference_fp16(m: int, k: int, n: int):
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = torch.randn(k, n, device="cuda")
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.float16)
    out = dequant_matmul(x, w_q.cuda(), scale.cuda())
    ref = dequant_matmul_reference(x, w_q.cuda(), scale.cuda())
    assert torch.allclose(out.float(), ref.float(), atol=1e-1, rtol=1e-2)


@have_kernel
@pytest.mark.parametrize("k,n", [(256, 128), (4096, 4096), (4096, 11008)])
def test_gemv_single_row_matches_reference(k: int, n: int):
    x = torch.randn(1, k, device="cuda", dtype=torch.float16)
    w = torch.randn(k, n, device="cuda")
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.float16)
    out = dequant_matmul(x, w_q.cuda(), scale.cuda())
    ref = dequant_matmul_reference(x, w_q.cuda(), scale.cuda())
    assert out.shape == (1, n)
    assert torch.allclose(out.float(), ref.float(), atol=1e-1, rtol=1e-2)


@have_kernel
def test_triton_preserves_shape_and_dtype():
    x = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 256, device="cuda")
    w_q, scale = quantize_weight_int8(w, scale_dtype=torch.bfloat16)
    out = dequant_matmul(x, w_q, scale)
    assert out.shape == (32, 256)
    assert out.dtype == torch.bfloat16
