"""Optional vLLM numerical-parity mode for accuracy evaluation.

vLLM normally fuses the BF16 residual addition and RMSNorm.  Transformers
performs the BF16 addition first and normalizes the rounded result.  Both are
mathematically equivalent, but the different floating-point order can cross a
subsequent FP4 quantization boundary and produce different generations.

The parity path materializes the BF16 residual sum before invoking vLLM's
native RMSNorm implementation.  Keeping the normalization as a native op
avoids the multi-kernel PyTorch decomposition used by the diagnostic path and
allows CUDA Graph replay without Inductor changing other BF16 boundaries.
"""

from __future__ import annotations

import os

import torch


_ENV_NAME = "LODIQ_VLLM_HF_RMSNORM"
_PATCH_MARKER = "_lodiq_hf_order_enabled"


@torch.library.custom_op("lodiq::rounded_residual_add", mutates_args=())
def _rounded_residual_add(
    x: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """Materialize the low-precision residual sum before normalization."""

    return x + residual


@_rounded_residual_add.register_fake
def _rounded_residual_add_fake(
    x: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(x)


def _env_enabled() -> bool:
    value = os.getenv(_ENV_NAME, "0").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{_ENV_NAME} must be a boolean flag, received {value!r}")


def hf_accuracy_compilation_config():
    """Return the fast vLLM configuration that preserves HF numerics.

    Inductor changes additional BF16 fusion boundaries in the model.  CUDA
    Graph replay alone preserves eager numerics and removes most decode launch
    overhead.  vLLM may safely downgrade FULL to FULL_DECODE_ONLY when the
    selected attention backend cannot capture prefill.
    """

    from vllm.config import CUDAGraphMode, CompilationConfig

    return CompilationConfig(
        level=0,
        cudagraph_mode=CUDAGraphMode.FULL,
    )


def maybe_enable_hf_rmsnorm_order() -> bool:
    """Match Transformers' residual-add/RMSNorm order when explicitly enabled."""

    if not _env_enabled():
        return False

    from vllm.model_executor.layers.layernorm import RMSNorm

    if getattr(RMSNorm, _PATCH_MARKER, False):
        return True

    original_forward = RMSNorm.forward
    original_forward_cuda = RMSNorm.forward_cuda
    original_forward_native = RMSNorm.forward_native

    def _residual_then_norm(self, x, residual, norm_impl):
        # Match Qwen3RMSNorm in Transformers.  This assignment is an explicit
        # BF16 rounding boundary: RMSNorm must consume the rounded residual,
        # rather than normalize the FP32 sum used by fused_add_rms_norm.
        rounded_residual = _rounded_residual_add(x, residual)
        normalized = norm_impl(self, rounded_residual, None)
        return normalized, rounded_residual

    def forward_cuda(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return original_forward_cuda(self, x, residual)

        return _residual_then_norm(self, x, residual, original_forward_cuda)

    def forward_native(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ):
        if residual is None:
            return original_forward_native(self, x, residual)

        return _residual_then_norm(self, x, residual, original_forward_native)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return original_forward(self, x, residual)

        # CustomOp binds its backend method during construction.  Keeping the
        # BF16 add at the module entry point makes the rounding boundary
        # visible to eager dispatch, Inductor tracing, and CUDA Graph capture.
        return _residual_then_norm(self, x, residual, original_forward)

    RMSNorm.forward = forward
    RMSNorm.forward_cuda = forward_cuda
    RMSNorm.forward_native = forward_native
    setattr(RMSNorm, _PATCH_MARKER, True)
    return True
