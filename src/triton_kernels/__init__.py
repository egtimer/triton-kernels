"""Small, tested Triton kernels for transformer inference, each with a PyTorch
reference and a benchmark."""

from __future__ import annotations

from triton_kernels.rmsnorm import rmsnorm, rmsnorm_reference
from triton_kernels.softmax import softmax, softmax_reference

__all__ = ["rmsnorm", "rmsnorm_reference", "softmax", "softmax_reference"]
