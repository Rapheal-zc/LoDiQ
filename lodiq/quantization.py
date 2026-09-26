"""Differentiable target-format QDQ used by every LoDiQ method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .backend.e8m0 import decode_e8m0, encode_e8m0
from .backend.fp4 import (
    E2M1_TABLE,
    fp4_weight_group_dequant,
    fp4_weight_group_quant,
    mxfp4_act_dequant,
    mxfp4_act_quant,
    nvfp4_qdq_lastdim,
    nvfp4_weight_group_dequant,
    nvfp4_weight_group_quant,
    quantize_to_fp4_e2m1,
)
from .backend.int4 import int4_qdq_lastdim
from .backend.types import E2M1_MAX, INT4_GROUP_SIZE, MXFP4_GROUP_SIZE, NVFP4_GROUP_SIZE

QuantFormat = Literal["mxfp4", "nvfp4", "int4"]


@dataclass(frozen=True)
class QuantFormatSpec:
    name: QuantFormat
    weight_dtype: str = "fp4"
    activation_dtype: str = "fp4"
    group_size: int = MXFP4_GROUP_SIZE
    scale_fmt: str = "ue8m0"


QUANT_FORMAT_SPECS = {
    "mxfp4": QuantFormatSpec("mxfp4"),
    "nvfp4": QuantFormatSpec("nvfp4", group_size=NVFP4_GROUP_SIZE, scale_fmt="e4m3+fp32"),
    "int4": QuantFormatSpec(
        "int4",
        weight_dtype="int4",
        activation_dtype="int4",
        group_size=INT4_GROUP_SIZE,
        scale_fmt="fp32",
    ),
}


def get_quant_format_spec(name: str) -> QuantFormatSpec:
    try:
        return QUANT_FORMAT_SPECS[name.lower()]
    except KeyError:
        supported = ", ".join(sorted(QUANT_FORMAT_SPECS))
        raise ValueError(f"Unsupported quant format {name!r}; choose one of: {supported}") from None


def quantize_e8m0_scale(scale: torch.Tensor) -> torch.Tensor:
    return decode_e8m0(encode_e8m0(scale.to(torch.float32))).reshape_as(scale)


def _reference_mxfp4_lastdim(x: torch.Tensor, group_size: int, out_dtype: torch.dtype) -> torch.Tensor:
    leading = x.shape[:-1]
    k = x.shape[-1]
    groups = x.to(torch.float32).reshape(*leading, k // group_size, group_size)
    amax = groups.abs().amax(dim=-1).clamp(min=1e-12)
    scale = quantize_e8m0_scale(amax / E2M1_MAX).unsqueeze(-1)
    codes = quantize_to_fp4_e2m1(groups / scale).long()
    table = E2M1_TABLE.to(device=x.device, dtype=torch.float32)
    return (table[codes] * scale).reshape(*leading, k).to(out_dtype)


def fake_quant_mxfp4_activation(
    x: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
) -> torch.Tensor:
    if x.shape[-1] % group_size:
        raise ValueError(f"last dim={x.shape[-1]} must be divisible by group_size={group_size}")
    out_dtype = x.dtype if out_dtype is None else out_dtype
    try:
        packed, scales = mxfp4_act_quant(x, group_size=group_size)
        q = mxfp4_act_dequant(packed, scales, group_size=group_size, out_dtype=out_dtype)
    except Exception:
        q = _reference_mxfp4_lastdim(x, group_size, out_dtype)
    return x + (q - x).detach() if ste and x.is_floating_point() else q


def fake_quant_mxfp4_weight(
    weight: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
) -> torch.Tensor:
    if weight.dim() != 2 or weight.shape[-1] % group_size:
        raise ValueError("weight must be 2D and its input width divisible by group_size")
    out_dtype = weight.dtype if out_dtype is None else out_dtype
    packed, scales = fp4_weight_group_quant(weight, group_size=group_size)
    q = fp4_weight_group_dequant(packed, scales, group_size=group_size).to(out_dtype)
    return weight + (q - weight).detach() if ste and weight.is_floating_point() else q


def fake_quant_nvfp4_activation(
    x: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    q = nvfp4_qdq_lastdim(x, group_size, global_scale=global_scale, out_dtype=out_dtype)
    return x + (q - x).detach() if ste and x.is_floating_point() else q


def fake_quant_nvfp4_weight(
    weight: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if weight.dim() != 2:
        raise ValueError("weight must be 2D")
    out_dtype = weight.dtype if out_dtype is None else out_dtype
    packed, block_scales, selected_global_scale = nvfp4_weight_group_quant(
        weight,
        group_size,
        global_scale=global_scale,
    )
    q = nvfp4_weight_group_dequant(
        packed,
        block_scales,
        selected_global_scale,
        group_size,
        out_dtype=out_dtype,
    )
    return weight + (q - weight).detach() if ste and weight.is_floating_point() else q


def fake_quant_int4_activation(
    x: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
) -> torch.Tensor:
    q = int4_qdq_lastdim(
        x,
        group_size,
        out_dtype=out_dtype,
        weight=False,
    )
    return x + (q - x).detach() if ste and x.is_floating_point() else q


def fake_quant_int4_weight(
    weight: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
) -> torch.Tensor:
    q = int4_qdq_lastdim(
        weight,
        group_size,
        out_dtype=out_dtype,
        weight=True,
    )
    return weight + (q - weight).detach() if ste and weight.is_floating_point() else q


def fake_quant_activation(
    x: torch.Tensor,
    *,
    quant_format: str = "mxfp4",
    group_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    spec = get_quant_format_spec(quant_format)
    selected_group_size = spec.group_size if group_size is None else group_size
    if spec.name == "mxfp4":
        if global_scale is not None:
            raise ValueError("global_scale is valid only for NVFP4")
        return fake_quant_mxfp4_activation(
            x, group_size=selected_group_size, out_dtype=out_dtype, ste=ste
        )
    if spec.name == "nvfp4":
        return fake_quant_nvfp4_activation(
            x,
            group_size=selected_group_size,
            out_dtype=out_dtype,
            ste=ste,
            global_scale=global_scale,
        )
    if global_scale is not None:
        raise ValueError("global_scale is valid only for NVFP4")
    return fake_quant_int4_activation(
        x,
        group_size=selected_group_size,
        out_dtype=out_dtype,
        ste=ste,
    )


def fake_quant_weight(
    weight: torch.Tensor,
    *,
    quant_format: str = "mxfp4",
    group_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    ste: bool = True,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    spec = get_quant_format_spec(quant_format)
    selected_group_size = spec.group_size if group_size is None else group_size
    if spec.name == "mxfp4":
        if global_scale is not None:
            raise ValueError("global_scale is valid only for NVFP4")
        return fake_quant_mxfp4_weight(
            weight,
            group_size=selected_group_size,
            out_dtype=out_dtype,
            ste=ste,
        )
    if spec.name == "nvfp4":
        return fake_quant_nvfp4_weight(
            weight,
            group_size=selected_group_size,
            out_dtype=out_dtype,
            ste=ste,
            global_scale=global_scale,
        )
    if global_scale is not None:
        raise ValueError("global_scale is valid only for NVFP4")
    return fake_quant_int4_weight(
        weight,
        group_size=selected_group_size,
        out_dtype=out_dtype,
        ste=ste,
    )
