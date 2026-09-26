"""MXFP4 weight + activation linear with CUTLASS and portable reference paths."""
import os
from typing import Any, Optional

import torch
from torch import nn

from lodiq.backend.e8m0 import e8m0_to_fp32_scales, fp32_scales_to_e8m0
from lodiq.backend.fp4 import (
    fp4_weight_group_dequant,
    fp4_weight_group_quant,
    mxfp4_act_dequant,
    mxfp4_inference_act_quant,
)
from lodiq.backend.types import MXFP4_GROUP_SIZE

# Guards the fp32 accumulator in the GEMM from overflow when nan_to_num leaves BF16_MAX
# (~3.4e38) in x. Sits orders of magnitude above any realistic activation (< 1e6).
_X_SAFE_MAX = 1e30


def _mxfp4_backend() -> str:
    """Resolve the public MXFP4 backend selector.

    ``native`` is the only public accelerated selector and denotes the SM120
    CUTLASS implementation. ``cutlass`` remains a compatibility alias for
    existing launch scripts; it must never select a distinct runtime.
    """
    backend = os.environ.get("LODIQ_MXFP4_BACKEND", "reference").lower()
    if backend == "cutlass":
        return "native"
    if backend not in {"native", "reference"}:
        raise ValueError(
            "LODIQ_MXFP4_BACKEND must be 'native' or 'reference' "
            "('cutlass' is accepted as a legacy alias for 'native')"
        )
    return backend


def mxfp4_scales_to_cutlass(scales: torch.Tensor) -> torch.Tensor:
    """Pack natural ``(rows, K/32)`` E8M0 bytes into CUTLASS' SM120 layout."""
    if scales.dim() != 2 or scales.dtype != torch.uint8:
        raise ValueError("MXFP4 scales must be a 2D uint8 tensor")
    rows, cols = scales.shape
    padded_rows = ((rows + 127) // 128) * 128
    padded_cols = ((cols + 3) // 4) * 4
    if padded_rows != rows or padded_cols != cols:
        # 127 encodes scale 1.0 and is a safe neutral value for predicated lanes.
        padded = torch.full(
            (padded_rows, padded_cols), 127, dtype=torch.uint8, device=scales.device
        )
        padded[:rows, :cols] = scales
    else:
        padded = scales.contiguous()
    blocks = padded.view(padded_rows // 128, 128, padded_cols // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def _pack_mxfp4_weight(weight: torch.Tensor, group_size: int, err_prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight matrix to packed E2M1 + uint8 E8M0 scales."""
    del err_prefix
    # Reference path — also the bit-exact fallback for CPU tests. Scales from
    # fp4_weight_group_quant are decode_e8m0(encode_e8m0(...)), so the exponent-
    # field bitcast in fp32_scales_to_e8m0 is lossless.
    packed_w, fp32_scales = fp4_weight_group_quant(weight, group_size=group_size)
    return packed_w, fp32_scales_to_e8m0(fp32_scales)


class MXFP4QuantLinear(nn.Module):
    """MXFP4 weight + MXFP4 activation reference linear (group=32, E8M0 scales)."""
    in_features: int
    out_features: int

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = MXFP4_GROUP_SIZE,
        scale_fmt: str = "ue8m0",
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        if group_size != MXFP4_GROUP_SIZE:
            raise ValueError(f"MXFP4QuantLinear requires group_size={MXFP4_GROUP_SIZE}, got {group_size}")
        if in_features % group_size != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        if scale_fmt.lower() != "ue8m0":
            raise ValueError(f"MXFP4QuantLinear only supports scale_fmt='ue8m0', got '{scale_fmt}'")

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size

        self.qweight = nn.Parameter(
            torch.empty((out_features, in_features // 2), dtype=torch.uint8, device=device), requires_grad=False
        )
        # E8M0 scales stored as uint8 directly — 4× smaller than fp32 and the native format the
        # kernel wants. from_linear encodes via the fast power-of-two bitcast; load_state_dict
        # expects the same uint8 layout (save path is the PyTorch default).
        self.w_scale = nn.Parameter(
            torch.empty((out_features, in_features // group_size), dtype=torch.uint8, device=device), requires_grad=False
        )
        self.register_buffer("_cutlass_w_scale", None, persistent=False)

        if bias: self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16, device=device), requires_grad=False)
        else: self.register_parameter("bias", None)

    def _packed_quant_gemm(
        self,
        packed_a: torch.Tensor,
        scales_a_u8: torch.Tensor | None,
        *,
        cutlass_scales_a: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MXFP4 GEMM from already quantized activation codes and E8M0 scales."""
        out = None
        backend = _mxfp4_backend()
        if packed_a.is_cuda and self.group_size == MXFP4_GROUP_SIZE and backend == "native":
            try:
                if torch.cuda.get_device_capability(packed_a.device) != (12, 0):
                    raise RuntimeError("MXFP4 CUTLASS backend requires an SM120 (RTX 50-series) GPU")
                from lodiq import _lodiq_mxfp4_cutlass

                scales_a_blocked = (
                    cutlass_scales_a
                    if cutlass_scales_a is not None
                    else mxfp4_scales_to_cutlass(scales_a_u8)
                )
                if self._cutlass_w_scale is None or self._cutlass_w_scale.device != self.w_scale.device:
                    self._cutlass_w_scale = mxfp4_scales_to_cutlass(self.w_scale)
                out = _lodiq_mxfp4_cutlass.matmul(
                    packed_a.contiguous(),
                    self.qweight.contiguous(),
                    scales_a_blocked,
                    self._cutlass_w_scale,
                )
            except MemoryError:
                raise
            except Exception as e:
                raise RuntimeError(f"MXFP4 native backend unavailable: {e}") from e
        if out is None:
            if scales_a_u8 is None:
                raise RuntimeError("reference MXFP4 path requires natural-layout E8M0 activation scales")
            scales_a = e8m0_to_fp32_scales(scales_a_u8)
            x_deq = mxfp4_act_dequant(packed_a, scales_a, self.group_size, out_dtype=torch.bfloat16)
            w_bf16 = fp4_weight_group_dequant(self.qweight, e8m0_to_fp32_scales(self.w_scale), self.group_size)
            out = x_deq @ w_bf16.T

        if self.bias is not None: out = out + self.bias
        return out

    def _quant_gemm(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Plain MXFP4 GEMM over a sanitized 2D bf16 activation."""
        if x_flat.is_cuda and _mxfp4_backend() == "native":
            try:
                from lodiq import _lodiq_mxfp4_cutlass

                packed_a, scales_a_blocked = _lodiq_mxfp4_cutlass.quantize(x_flat.contiguous())
                return self._packed_quant_gemm(packed_a, None, cutlass_scales_a=scales_a_blocked)
            except MemoryError:
                raise
            except Exception as e:
                raise RuntimeError(f"MXFP4 native activation quantization unavailable: {e}") from e
        packed_a, scales_a = mxfp4_inference_act_quant(x_flat, self.group_size)
        return self._packed_quant_gemm(packed_a, fp32_scales_to_e8m0(scales_a))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        # Fused sanitize + bound in one kernel: nan → 0, ±inf → ±_X_SAFE_MAX directly.
        # Prevents fp32-accumulator overflow in the GEMM on both kernel and fallback paths.
        x_flat = torch.nan_to_num(x_flat, nan=0.0, posinf=_X_SAFE_MAX, neginf=-_X_SAFE_MAX)
        return self._quant_gemm(x_flat).view(out_shape)

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        group_size: int = MXFP4_GROUP_SIZE,
        scale_fmt: str = "ue8m0",
        # Accepted for pipeline compatibility but unused here:
        name: Optional[str] = None,
        fp8_fmt: Optional[str] = None,
        operators: Any = None,
    ) -> "MXFP4QuantLinear":
        """Convert an nn.Linear to MXFP4QuantLinear (weights quantized via fp4_weight_group_quant)."""
        packed_w, scales_u8 = _pack_mxfp4_weight(module.weight.data, group_size, "MXFP4 init fast path unavailable")

        q = cls(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            group_size=group_size,
            scale_fmt=scale_fmt,
            device=module.weight.device,
        )
        q.qweight.data.copy_(packed_w)
        q.w_scale.data.copy_(scales_u8)
        if module.bias is not None: q.bias.data.copy_(module.bias.data.to(torch.bfloat16))

        return q


def _validate_permutation(perm: torch.Tensor, in_features: int) -> torch.Tensor:
    perm = perm.detach().to(dtype=torch.long)
    if perm.dim() != 1 or perm.numel() != in_features:
        raise ValueError(f"perm must be a 1D tensor with {in_features} entries, got shape={tuple(perm.shape)}")
    if not torch.equal(torch.sort(perm.cpu()).values, torch.arange(in_features, dtype=torch.long)):
        raise ValueError("perm must be a full permutation of input channels")
    return perm


class RCMXFP4Linear(MXFP4QuantLinear):
    """RC MXFP4 linear using K-dim augmentation for the residual tail.

    The augmented-K layout matches the RC reference CUDA kernels (reorder_x/reorder_w in
    LoDiQ packed-layout specification): ``perm`` places the S outlier channels in the
    reordered tail, and each 32-channel tail group is immediately followed by its residual group::

        [ reordered non-outlier channels (K - S) | p_0 r_0 p_1 r_1 ... ]

    On the weight side ``r_g`` duplicates ``p_g``'s columns (identical codes and scale); on the
    activation side ``r_g`` carries the requantized quant error ``x - dequant(quant(x))`` of
    ``p_g``. A fused reorder+quantize kernel emits each tail group and its residual as one
    contiguous packed store, exactly like the reference kernels, and the MXFP4 GEMM consumes
    those codes and scales directly.
    """
    residual_features: int
    augmented_in_features: int

    def __init__(
        self,
        in_features: int,
        out_features: int,
        residual_features: int,
        bias: bool = False,
        group_size: int = MXFP4_GROUP_SIZE,
        scale_fmt: str = "ue8m0",
        device: Optional[torch.device] = None,
    ):
        if not 0 <= residual_features <= in_features or residual_features % group_size != 0:
            raise ValueError(f"residual_features={residual_features} must be in [0, {in_features}] and divisible by group_size={group_size}")
        if in_features % group_size != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        # The parent sizes qweight/w_scale for the augmented K; in_features then reverts to the logical input width.
        super().__init__(in_features + residual_features, out_features, bias=bias, group_size=group_size, scale_fmt=scale_fmt, device=device)
        self.augmented_in_features = in_features + residual_features
        self.in_features = in_features
        self.residual_features = residual_features

        self.register_buffer("perm", torch.empty(in_features, dtype=torch.long, device=device), persistent=True)
        self.register_buffer("_native_perm", None, persistent=False)

    def _augment_activation_quantized_reference(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the final RC packed activation with portable tensor operations."""
        split = self.in_features - self.residual_features
        x_perm = x_flat[:, self.perm]
        packed_x, scales_x = mxfp4_inference_act_quant(x_perm, self.group_size)
        x_deq = mxfp4_act_dequant(packed_x, scales_x, self.group_size, out_dtype=torch.bfloat16)
        if self.residual_features == 0:
            return packed_x, fp32_scales_to_e8m0(scales_x)
        residual = x_perm[:, split:] - x_deq[:, split:]
        packed_r, scales_r = mxfp4_inference_act_quant(residual, self.group_size)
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
        packed_aug = torch.cat((packed_x[:, :split_bytes], packed_tail), dim=1)
        scales_aug = torch.cat((scales_x[:, :split_groups], scales_tail), dim=1)
        return packed_aug, fp32_scales_to_e8m0(scales_aug)

    def _augment_activation_quantized(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the packed activation through the portable reference path."""
        return self._augment_activation_quantized_reference(x_flat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        x_flat = torch.nan_to_num(x_flat, nan=0.0, posinf=_X_SAFE_MAX, neginf=-_X_SAFE_MAX)
        if x_flat.is_cuda and _mxfp4_backend() == "native":
            try:
                from lodiq import _lodiq_mxfp4_cutlass

                if self._native_perm is None or self._native_perm.device != x_flat.device:
                    self._native_perm = self.perm.to(device=x_flat.device, dtype=torch.int32).contiguous()
                packed_a, scales_a_blocked = _lodiq_mxfp4_cutlass.reorder_quantize(
                    x_flat.contiguous(), self._native_perm, self.residual_features
                )
                return self._packed_quant_gemm(packed_a, None, cutlass_scales_a=scales_a_blocked).view(out_shape)
            except MemoryError:
                raise
            except Exception as e:
                raise RuntimeError(f"MXFP4 native RC preprocessing unavailable: {e}") from e
        packed_a, scales_a_u8 = self._augment_activation_quantized(x_flat)
        return self._packed_quant_gemm(packed_a, scales_a_u8).view(out_shape)

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        perm: torch.Tensor,
        localized_channels: int,
        group_size: int = MXFP4_GROUP_SIZE,
        scale_fmt: str = "ue8m0",
        name: Optional[str] = None,
        fp8_fmt: Optional[str] = None,
        operators: Any = None,
    ) -> "RCMXFP4Linear":
        del name, fp8_fmt, operators
        device = module.weight.device
        perm = _validate_permutation(perm, module.in_features).to(device)

        q = cls(
            in_features=module.in_features,
            out_features=module.out_features,
            residual_features=localized_channels,
            bias=module.bias is not None,
            group_size=group_size,
            scale_fmt=scale_fmt,
            device=device,
        )
        q.perm.copy_(perm)

        split = module.in_features - localized_channels
        w_perm = module.weight.detach().to(device=device, dtype=torch.bfloat16)[:, perm]
        if localized_channels == 0:
            weight_aug = w_perm
        else:
            w_tail = w_perm[:, split:].unflatten(1, (-1, group_size))
            weight_aug = torch.cat([w_perm[:, :split], torch.stack((w_tail, w_tail), dim=2).flatten(1)], dim=1)

        packed_w, scales_u8 = _pack_mxfp4_weight(weight_aug, group_size, "RC MXFP4 init fast path unavailable")
        q.qweight.data.copy_(packed_w)
        q.w_scale.data.copy_(scales_u8)
        if module.bias is not None: q.bias.data.copy_(module.bias.data.to(torch.bfloat16))
        return q
