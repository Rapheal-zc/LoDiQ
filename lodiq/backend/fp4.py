"""Reference E2M1 packing plus MXFP4 and NVFP4 quantization."""

from __future__ import annotations

from typing import Tuple

import torch

from .e8m0 import decode_e8m0, e8m0_to_fp32_scales, encode_e8m0
from .types import E2M1_MAX, E4M3_MAX, E4M3_MIN_POS, MXFP4_GROUP_SIZE, NVFP4_GROUP_SIZE

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


@torch.no_grad()
def quantize_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs().clamp_max(6.0)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device, dtype=ax.dtype)
    idx = torch.bucketize(ax, boundaries)
    idx = idx + (ax.unsqueeze(-1) == boundaries[[1, 3, 5]]).any(dim=-1).to(idx.dtype)
    code = idx.to(torch.uint8)
    return code | (((x < 0) & (idx != 0)).to(torch.uint8) << 3)


@torch.no_grad()
def quantize_to_fp4_e2m1_lower_ties(x: torch.Tensor) -> torch.Tensor:
    """Encode E2M1 with exact midpoints assigned to the lower interval.

    The released MXFP4 inference kernel uses this convention for activations,
    matching the kernel used to produce the paper results. Training fake-QDQ,
    weight packing, and NVFP4 retain round-to-nearest-even semantics through
    :func:`quantize_to_fp4_e2m1`.
    """
    ax = x.abs().clamp_max(6.0)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device, dtype=ax.dtype)
    idx = torch.bucketize(ax, boundaries, right=False)
    code = idx.to(torch.uint8)
    return code | (((x < 0) & (idx != 0)).to(torch.uint8) << 3)


def _unpack_fp4_to_e2m1(packed: torch.Tensor) -> torch.Tensor:
    rows, packed_width = packed.shape
    nibbles = torch.empty((rows, packed_width * 2), dtype=torch.int32, device=packed.device)
    nibbles[:, 0::2] = (packed & 0x0F).to(torch.int32)
    nibbles[:, 1::2] = ((packed >> 4) & 0x0F).to(torch.int32)
    return E2M1_TABLE.to(packed.device)[nibbles]


@torch.no_grad()
def fp4_weight_group_quant(w: torch.Tensor, group_size: int = MXFP4_GROUP_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    if w.dim() != 2 or w.shape[1] % group_size:
        raise ValueError("weight must be 2D and divisible into MXFP4 groups")
    rows, width = w.shape
    groups = w.float().view(rows, width // group_size, group_size)
    amax = groups.abs().amax(dim=2).clamp(min=1e-12)
    scales = decode_e8m0(encode_e8m0(amax / E2M1_MAX))
    codes = quantize_to_fp4_e2m1(groups / scales.unsqueeze(2)).view(rows, width)
    pairs = codes.view(rows, width // 2, 2)
    packed = (pairs[:, :, 0] & 0x0F) | (pairs[:, :, 1] << 4)
    return packed, scales


@torch.no_grad()
def fp4_weight_group_dequant(packed: torch.Tensor, scales: torch.Tensor, group_size: int = MXFP4_GROUP_SIZE) -> torch.Tensor:
    rows, packed_width = packed.shape
    width = packed_width * 2
    values = _unpack_fp4_to_e2m1(packed).view(rows, width // group_size, group_size)
    return (values * scales.unsqueeze(-1)).view(rows, width).to(torch.bfloat16)


@torch.no_grad()
def mxfp4_act_quant(x: torch.Tensor, group_size: int = MXFP4_GROUP_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.shape[-1] % group_size:
        raise ValueError("activation width must be divisible into MXFP4 groups")
    leading = x.shape[:-1]
    width = x.shape[-1]
    groups = x.float().reshape(*leading, width // group_size, group_size)
    amax = groups.abs().amax(dim=-1).clamp(min=1e-12)
    scales = decode_e8m0(encode_e8m0(amax / E2M1_MAX))
    codes = quantize_to_fp4_e2m1(groups / scales.unsqueeze(-1)).reshape(*leading, width)
    pairs = codes.reshape(*leading, width // 2, 2)
    packed = (pairs[..., 0] & 0x0F) | (pairs[..., 1] << 4)
    return packed, scales


@torch.no_grad()
def mxfp4_inference_act_quant(
    x: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack MXFP4 inference activations with the paper kernel's tie rule."""
    if x.shape[-1] % group_size:
        raise ValueError("activation width must be divisible into MXFP4 groups")
    leading = x.shape[:-1]
    width = x.shape[-1]
    groups = x.float().reshape(*leading, width // group_size, group_size)
    amax = groups.abs().amax(dim=-1).clamp(min=1e-12)
    scales = decode_e8m0(encode_e8m0(amax / E2M1_MAX))
    codes = quantize_to_fp4_e2m1_lower_ties(groups / scales.unsqueeze(-1)).reshape(*leading, width)
    pairs = codes.reshape(*leading, width // 2, 2)
    packed = (pairs[..., 0] & 0x0F) | (pairs[..., 1] << 4)
    return packed, scales


@torch.no_grad()
def mxfp4_act_dequant(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    leading = packed.shape[:-1]
    packed_width = packed.shape[-1]
    width = packed_width * 2
    values = _unpack_fp4_to_e2m1(packed.reshape(-1, packed_width)).reshape(*leading, width // group_size, group_size)
    result = (values * scales.unsqueeze(-1)).reshape(*leading, width)
    if out_dtype in (torch.bfloat16, torch.float16):
        result = result.clamp(-torch.finfo(out_dtype).max, torch.finfo(out_dtype).max)
    return result.to(out_dtype)


def compute_nvfp4_global_scale(x: torch.Tensor, *, min_scale: float = 1e-8) -> torch.Tensor:
    """Return the tensor scale used by the NVFP4 two-level scaling recipe."""
    return (x.detach().abs().amax().float() / (E2M1_MAX * E4M3_MAX)).clamp(min=min_scale)


@torch.no_grad()
def nvfp4_weight_group_quant(
    weight: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    *,
    global_scale: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 2D tensor as E2M1 with E4M3 block and FP32 tensor scales."""
    if group_size != NVFP4_GROUP_SIZE:
        raise ValueError(f"NVFP4 requires group_size={NVFP4_GROUP_SIZE}, got {group_size}")
    if weight.dim() != 2 or weight.shape[1] % group_size:
        raise ValueError("weight must be 2D and divisible into NVFP4 groups")
    rows, width = weight.shape
    groups = weight.float().reshape(rows, width // group_size, group_size)
    alpha = compute_nvfp4_global_scale(weight) if global_scale is None else torch.as_tensor(
        global_scale, device=weight.device, dtype=torch.float32
    ).clamp(min=1e-8)
    ideal = groups.abs().amax(dim=-1) / (E2M1_MAX * alpha)
    block_scales = ideal.clamp(min=E4M3_MIN_POS, max=E4M3_MAX).to(torch.float8_e4m3fn)
    effective = (block_scales.float() * alpha).clamp(min=1e-12).unsqueeze(-1)
    codes = quantize_to_fp4_e2m1(groups / effective).reshape(rows, width)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), block_scales.contiguous(), alpha.reshape(())


@torch.no_grad()
def nvfp4_weight_group_dequant(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if group_size != NVFP4_GROUP_SIZE:
        raise ValueError(f"NVFP4 requires group_size={NVFP4_GROUP_SIZE}, got {group_size}")
    rows, packed_width = packed.shape
    width = packed_width * 2
    values = _unpack_fp4_to_e2m1(packed).reshape(rows, width // group_size, group_size)
    scales = block_scales.float() * torch.as_tensor(global_scale, device=packed.device, dtype=torch.float32)
    return (values * scales.unsqueeze(-1)).reshape(rows, width).to(out_dtype)


@torch.no_grad()
def nvfp4_qdq_lastdim(
    x: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    *,
    global_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference NVFP4 QDQ over the last dimension."""
    if group_size != NVFP4_GROUP_SIZE:
        raise ValueError(f"NVFP4 requires group_size={NVFP4_GROUP_SIZE}, got {group_size}")
    if x.shape[-1] % group_size:
        raise ValueError(f"last dim={x.shape[-1]} must be divisible by group_size={group_size}")
    out_dtype = x.dtype if out_dtype is None else out_dtype
    groups = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    alpha = compute_nvfp4_global_scale(x) if global_scale is None else torch.as_tensor(
        global_scale, device=x.device, dtype=torch.float32
    ).clamp(min=1e-8)
    ideal = groups.abs().amax(dim=-1) / (E2M1_MAX * alpha)
    block_scales = ideal.clamp(min=E4M3_MIN_POS, max=E4M3_MAX).to(torch.float8_e4m3fn).float()
    effective = (block_scales * alpha).clamp(min=1e-12).unsqueeze(-1)
    codes = quantize_to_fp4_e2m1(groups / effective).long()
    table = E2M1_TABLE.to(device=x.device, dtype=torch.float32)
    return (table[codes] * effective).reshape_as(x).to(out_dtype)


def nvfp4_scales_to_blocked(scales: torch.Tensor) -> torch.Tensor:
    """Convert row-major E4M3 block scales to the SM120 block-scaled GEMM layout."""
    if scales.dim() != 2:
        raise ValueError(f"Expected 2D scales, got {scales.dim()}D")
    rows, cols = scales.shape
    if cols % 4:
        raise ValueError(f"scale columns ({cols}) must be divisible by 4")
    # SM120 scale-factor tiles are 128 rows wide.  GEMM supports a tail N
    # dimension, so pad only the scale-factor storage for non-multiple rows.
    padded_rows = ((rows + 127) // 128) * 128
    if padded_rows != rows:
        padded = torch.ones((padded_rows, cols), dtype=scales.dtype, device=scales.device)
        padded[:rows].copy_(scales)
        scales = padded
        rows = padded_rows
    blocks = scales.contiguous().view(rows // 128, 128, cols // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()
