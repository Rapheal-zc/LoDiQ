"""Portable symmetric group-wise INT4 packing and reference linear modules.

The protocol matches the INT4 W4A4 experiments used by LoDiQ: groups contain
128 values, scales are FP32 with zero point zero, activations use the signed
range ``[-7, 7]``, and weights use the two's-complement range ``[-8, 7]``.
Packed tensors store the first value in the low nibble of each byte.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .types import INT4_GROUP_SIZE

INT4_MAX = 7
INT4_ACT_MIN = -7
INT4_WEIGHT_MIN = -8
_SCALE_EPS = 1e-12


def _validate_last_dim(x: torch.Tensor, group_size: int) -> None:
    if group_size != INT4_GROUP_SIZE:
        raise ValueError(f"INT4 requires group_size={INT4_GROUP_SIZE}, got {group_size}")
    if x.shape[-1] % group_size:
        raise ValueError(
            f"last dim={x.shape[-1]} must be divisible by group_size={group_size}"
        )


@torch.no_grad()
def pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values into low-nibble-first uint8 storage."""
    if values.shape[-1] % 2:
        raise ValueError("INT4 packing requires an even last dimension")
    if values.numel():
        minimum = int(values.min().item())
        maximum = int(values.max().item())
        if minimum < INT4_WEIGHT_MIN or maximum > INT4_MAX:
            raise ValueError(f"INT4 values must lie in [-8, 7], got [{minimum}, {maximum}]")
    nibbles = (values.to(torch.int16) & 0x0F).to(torch.uint8)
    return (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()


@torch.no_grad()
def unpack_signed_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack low-nibble-first two's-complement INT4 values to int8."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed INT4 tensor must be uint8, got {packed.dtype}")
    low = (packed & 0x0F).to(torch.int16)
    high = ((packed >> 4) & 0x0F).to(torch.int16)
    unsigned = torch.stack((low, high), dim=-1).flatten(-2)
    return torch.where(unsigned >= 8, unsigned - 16, unsigned).to(torch.int8)


@torch.no_grad()
def _quantize_groups(
    x: torch.Tensor,
    *,
    group_size: int,
    qmin: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_last_dim(x, group_size)
    groups = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    scales = (groups.abs().amax(dim=-1) / float(INT4_MAX)).clamp(min=_SCALE_EPS)
    codes = (
        (groups / scales.unsqueeze(-1))
        .round()
        .clamp(qmin, INT4_MAX)
        .to(torch.int8)
        .reshape_as(x)
    )
    return codes, scales.to(torch.float32).contiguous()


@torch.no_grad()
def int4_weight_group_quant(
    weight: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got {weight.dim()}D")
    codes, scales = _quantize_groups(
        weight,
        group_size=group_size,
        qmin=INT4_WEIGHT_MIN,
    )
    return pack_signed_int4(codes), scales


@torch.no_grad()
def int4_weight_group_dequant(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if packed.dim() != 2:
        raise ValueError(f"packed weight must be 2D, got {packed.dim()}D")
    width = packed.shape[-1] * 2
    if width % group_size:
        raise ValueError("packed weight width is not divisible into INT4 groups")
    expected_scales = (packed.shape[0], width // group_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(f"weight scales must have shape {expected_scales}, got {tuple(scales.shape)}")
    codes = unpack_signed_int4(packed).float().reshape(
        packed.shape[0], width // group_size, group_size
    )
    return (codes * scales.float().unsqueeze(-1)).reshape(packed.shape[0], width).to(out_dtype)


@torch.no_grad()
def int4_act_quant(
    x: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scales = _quantize_groups(
        x,
        group_size=group_size,
        qmin=INT4_ACT_MIN,
    )
    return pack_signed_int4(codes), scales


@torch.no_grad()
def int4_act_dequant(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    width = packed.shape[-1] * 2
    if width % group_size:
        raise ValueError("packed activation width is not divisible into INT4 groups")
    expected_scales = (*packed.shape[:-1], width // group_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"activation scales must have shape {expected_scales}, got {tuple(scales.shape)}"
        )
    codes = unpack_signed_int4(packed).float().reshape(
        *packed.shape[:-1], width // group_size, group_size
    )
    return (codes * scales.float().unsqueeze(-1)).reshape(*packed.shape[:-1], width).to(out_dtype)


@torch.no_grad()
def int4_qdq_lastdim(
    x: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    *,
    out_dtype: torch.dtype | None = None,
    weight: bool = False,
) -> torch.Tensor:
    """Apply the paper's reference group-wise INT4 QDQ over the last dimension."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if weight:
        if x.dim() != 2:
            raise ValueError(f"weight must be 2D, got {x.dim()}D")
        packed, scales = int4_weight_group_quant(x, group_size)
        return int4_weight_group_dequant(
            packed,
            scales,
            group_size,
            out_dtype=out_dtype,
        )
    packed, scales = int4_act_quant(x, group_size)
    return int4_act_dequant(packed, scales, group_size, out_dtype=out_dtype)


def _validate_permutation(perm: torch.Tensor, in_features: int) -> torch.Tensor:
    perm = perm.detach().to(dtype=torch.long)
    if perm.dim() != 1 or perm.numel() != in_features:
        raise ValueError(f"perm must contain {in_features} entries, got shape={tuple(perm.shape)}")
    if not torch.equal(torch.sort(perm.cpu()).values, torch.arange(in_features)):
        raise ValueError("perm must be a full permutation of input channels")
    return perm


class INT4QuantLinear(nn.Module):
    """Portable packed W4A4 linear with optional LoDiQ residual expansion.

    This module is the correctness runtime for the paper's INT4 extension. It
    intentionally makes no native-kernel or latency claim.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        group_size: int = INT4_GROUP_SIZE,
        perm: torch.Tensor | None = None,
        residual_features: int = 0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if group_size != INT4_GROUP_SIZE:
            raise ValueError(f"INT4 requires group_size={INT4_GROUP_SIZE}, got {group_size}")
        if in_features % group_size:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        if not 0 <= residual_features <= in_features or residual_features % group_size:
            raise ValueError(
                f"residual_features={residual_features} must be in [0, {in_features}] "
                f"and divisible by group_size={group_size}"
            )
        selected_perm = torch.arange(in_features) if perm is None else perm
        selected_perm = _validate_permutation(selected_perm, in_features).to(device=device)

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.residual_features = residual_features
        self.augmented_in_features = in_features + residual_features
        self.register_buffer("perm", selected_perm, persistent=True)
        self.qweight = nn.Parameter(
            torch.empty(
                out_features,
                self.augmented_in_features // 2,
                dtype=torch.uint8,
                device=device,
            ),
            requires_grad=False,
        )
        self.w_scale = nn.Parameter(
            torch.empty(
                out_features,
                self.augmented_in_features // group_size,
                dtype=torch.float32,
                device=device,
            ),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=torch.bfloat16, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def _augment_activation_quantized(
        self,
        x_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_perm = x_flat.index_select(1, self.perm)
        packed_x, scales_x = int4_act_quant(x_perm, self.group_size)
        if self.residual_features == 0:
            return packed_x, scales_x

        split = self.in_features - self.residual_features
        x_deq = int4_act_dequant(
            packed_x,
            scales_x,
            self.group_size,
            out_dtype=x_flat.dtype,
        )
        residual = x_perm[:, split:] - x_deq[:, split:]
        packed_r, scales_r = int4_act_quant(residual, self.group_size)

        split_bytes = split // 2
        split_groups = split // self.group_size
        bytes_per_group = self.group_size // 2
        packed_tail = torch.stack(
            (
                packed_x[:, split_bytes:].unflatten(1, (-1, bytes_per_group)),
                packed_r.unflatten(1, (-1, bytes_per_group)),
            ),
            dim=2,
        ).flatten(1)
        scales_tail = torch.stack((scales_x[:, split_groups:], scales_r), dim=2).flatten(1)
        return (
            torch.cat((packed_x[:, :split_bytes], packed_tail), dim=1),
            torch.cat((scales_x[:, :split_groups], scales_tail), dim=1),
        )

    def _packed_quant_gemm(
        self,
        packed_x: torch.Tensor,
        x_scales: torch.Tensor,
    ) -> torch.Tensor:
        rows = packed_x.shape[0]
        groups = self.augmented_in_features // self.group_size
        x_codes = unpack_signed_int4(packed_x).float().reshape(rows, groups, self.group_size)
        w_codes = unpack_signed_int4(self.qweight).float().reshape(
            self.out_features,
            groups,
            self.group_size,
        )
        partial = torch.einsum("mgk,ogk->mog", x_codes, w_codes)
        output = (
            partial
            * x_scales.float().unsqueeze(1)
            * self.w_scale.float().unsqueeze(0)
        ).sum(dim=-1)
        if self.bias is not None:
            output = output + self.bias.float()
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = (*x.shape[:-1], self.out_features)
        x_flat = x.reshape(-1, x.shape[-1])
        x_flat = torch.nan_to_num(x_flat, nan=0.0, posinf=1e30, neginf=-1e30)
        packed_x, x_scales = self._augment_activation_quantized(x_flat)
        return self._packed_quant_gemm(packed_x, x_scales).to(x.dtype).view(out_shape)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        group_size: int = INT4_GROUP_SIZE,
    ) -> "INT4QuantLinear":
        output = cls(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            group_size=group_size,
            device=module.weight.device,
        )
        packed, scales = int4_weight_group_quant(module.weight.detach(), group_size)
        output.qweight.copy_(packed)
        output.w_scale.copy_(scales)
        if module.bias is not None:
            output.bias.copy_(module.bias.detach().to(torch.bfloat16))
        return output
