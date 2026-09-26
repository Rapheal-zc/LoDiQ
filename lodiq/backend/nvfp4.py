"""Packed NVFP4 runtime with an optional SM120 fused path."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .fp4 import (
    compute_nvfp4_global_scale,
    nvfp4_qdq_lastdim,
    nvfp4_scales_to_blocked,
    nvfp4_weight_group_dequant,
    nvfp4_weight_group_quant,
)
from .types import NVFP4_GROUP_SIZE

logger = logging.getLogger(__name__)

try:
    from lodiq import _lodiq_nvfp4 as _native_extension
except ImportError as error:
    _native_extension = None
    _NATIVE_IMPORT_ERROR = error
else:
    _NATIVE_IMPORT_ERROR = None

_NATIVE_DISABLED = False
_NATIVE_INPUT_WIDTHS = {
    512,
    1408,
    2048,
    2816,
    3072,
    3584,
    4096,
    5120,
    6144,
    8192,
    11008,
    11264,
    12288,
    13824,
    14336,
    18944,
    25600,
}


def native_nvfp4_available(device: torch.device | str | int | None = None) -> bool:
    """Return whether the optional fused backend can run on an RTX 50-series GPU."""
    if os.environ.get("LODIQ_NVFP4_BACKEND", "auto").lower() == "reference":
        return False
    if _native_extension is None or _NATIVE_DISABLED or not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability(device) == (12, 0)
    except (AssertionError, RuntimeError, ValueError):
        return False


def native_nvfp4_import_error() -> Exception | None:
    return _NATIVE_IMPORT_ERROR


def _disable_native(error: Exception) -> None:
    global _NATIVE_DISABLED
    _NATIVE_DISABLED = True
    logger.warning(
        "LoDiQ NVFP4 fused backend failed (%s: %s); using reference QDQ for this process.",
        type(error).__name__,
        error,
    )


def _validate_permutation(perm: torch.Tensor, width: int) -> torch.Tensor:
    perm = perm.detach().to(dtype=torch.long)
    if perm.shape != (width,):
        raise ValueError(f"perm must have shape ({width},), got {tuple(perm.shape)}")
    if not torch.equal(torch.sort(perm.cpu()).values, torch.arange(width)):
        raise ValueError("perm must be a full input-channel permutation")
    return perm


class NVFP4QuantLinear(nn.Module):
    """NVFP4 W4A4 linear with reference QDQ and optional SM120 execution."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        group_size: int = NVFP4_GROUP_SIZE,
        perm: torch.Tensor | None = None,
        residual_features: int = 0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        if group_size != NVFP4_GROUP_SIZE:
            raise ValueError(f"NVFP4 requires group_size={NVFP4_GROUP_SIZE}, got {group_size}")
        if in_features % group_size:
            raise ValueError(f"in_features={in_features} must be divisible by {group_size}")
        if not 0 <= residual_features <= in_features or residual_features % group_size:
            raise ValueError("residual_features must be in range and divisible by group_size")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.residual_features = int(residual_features)
        self.augmented_in_features = self.in_features + self.residual_features
        permutation = torch.arange(in_features) if perm is None else _validate_permutation(perm, in_features)
        self.register_buffer("perm", permutation.to(device=device, dtype=torch.long), persistent=True)
        self.register_buffer(
            "qweight",
            torch.empty((out_features, self.augmented_in_features // 2), dtype=torch.uint8, device=device),
            persistent=True,
        )
        self.register_buffer(
            "w_scale",
            torch.empty(
                (out_features, self.augmented_in_features // group_size),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            persistent=True,
        )
        self.register_buffer("global_scale", torch.empty((), dtype=torch.float32, device=device), persistent=True)
        self.register_buffer("_native_w_scale", None, persistent=False)
        # The SM120 reorder kernel consumes int16 indices. Cache this invariant
        # device conversion instead of recreating it at every Linear call.
        self.register_buffer("_native_perm", None, persistent=False)
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16, device=device), persistent=True)
        else:
            self.register_buffer("bias", None, persistent=True)

    def _reference_activation(self, x: torch.Tensor) -> torch.Tensor:
        x_perm = x.index_select(-1, self.perm)
        # The fused SM120 path receives BF16 values after global normalization.
        # Preserve that rounding here so reference QDQ is a faithful fallback.
        alpha = compute_nvfp4_global_scale(x)
        normalized = (x_perm.float() / alpha).to(torch.bfloat16)
        primary = nvfp4_qdq_lastdim(
            normalized, self.group_size, global_scale=torch.ones_like(alpha), out_dtype=torch.bfloat16
        )
        if self.residual_features == 0:
            return (primary * alpha).to(torch.bfloat16)
        split = self.in_features - self.residual_features
        residual = nvfp4_qdq_lastdim(
            normalized[:, split:] - primary[:, split:],
            self.group_size,
            global_scale=torch.ones_like(alpha),
            out_dtype=torch.bfloat16,
        )
        primary_tail = primary[:, split:].unflatten(1, (-1, self.group_size))
        residual_tail = residual.unflatten(1, (-1, self.group_size))
        tail = torch.stack((primary_tail, residual_tail), dim=2).flatten(1)
        return (torch.cat((primary[:, :split], tail), dim=1) * alpha).to(torch.bfloat16)

    def _reference_forward(self, x: torch.Tensor) -> torch.Tensor:
        activation = self._reference_activation(x)
        weight = nvfp4_weight_group_dequant(
            self.qweight,
            self.w_scale,
            self.global_scale,
            self.group_size,
            out_dtype=torch.bfloat16,
        )
        return F.linear(activation, weight, self.bias)

    def _native_forward(self, x: torch.Tensor) -> torch.Tensor:
        assert _native_extension is not None
        alpha = (_native_extension.compute_global_amax(x) / 2688.0).clamp(min=1.0e-8)
        if self._native_perm is None or self._native_perm.device != self.perm.device:
            self._native_perm = self.perm.to(dtype=torch.int16).contiguous()
        packed_x, activation_scales = _native_extension.reorder_quantize_x_scaled(
            x, self._native_perm, self.residual_features, alpha
        )
        if self._native_w_scale is None or self._native_w_scale.device != self.w_scale.device:
            blocked = nvfp4_scales_to_blocked(self.w_scale)
            self._native_w_scale = blocked.view(torch.uint8).contiguous()
        output = _native_extension.matmul(
            packed_x,
            self.qweight,
            activation_scales,
            self._native_w_scale,
            (alpha * self.global_scale).contiguous(),
        )
        return output if self.bias is None else output + self.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        x_flat = torch.nan_to_num(x_flat, nan=0.0, posinf=1e30, neginf=-1e30)
        use_native = (
            native_nvfp4_available(x_flat.device)
            and self.in_features in _NATIVE_INPUT_WIDTHS
            and self.out_features % 8 == 0
            and self.augmented_in_features % 128 == 0
        )
        if use_native:
            try:
                return self._native_forward(x_flat).view(output_shape)
            except (RuntimeError, ValueError) as error:
                if os.environ.get("LODIQ_NVFP4_BACKEND", "auto").lower() == "native":
                    raise
                _disable_native(error)
        elif os.environ.get("LODIQ_NVFP4_BACKEND", "auto").lower() == "native":
            raise RuntimeError(
                f"NVFP4 native backend does not support Linear shape "
                f"({self.out_features}, {self.in_features}) on {x_flat.device}"
            )
        return self._reference_forward(x_flat).view(output_shape)

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        perm: torch.Tensor | None = None,
        residual_features: int = 0,
    ) -> "NVFP4QuantLinear":
        permutation = torch.arange(module.in_features, device=module.weight.device) if perm is None else perm
        permutation = _validate_permutation(permutation, module.in_features).to(module.weight.device)
        weight = module.weight.detach().index_select(1, permutation)
        if residual_features:
            split = module.in_features - residual_features
            tail = weight[:, split:].unflatten(1, (-1, NVFP4_GROUP_SIZE))
            weight = torch.cat((weight[:, :split], torch.stack((tail, tail), dim=2).flatten(1)), dim=1)
        qweight, block_scales, global_scale = nvfp4_weight_group_quant(weight)
        result = cls(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            perm=permutation,
            residual_features=residual_features,
            device=module.weight.device,
        )
        result.qweight.copy_(qweight)
        result.w_scale.copy_(block_scales)
        result.global_scale.copy_(global_scale)
        if module.bias is not None:
            result.bias.copy_(module.bias.detach().to(torch.bfloat16))
        return result
