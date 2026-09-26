"""LoDiQ packed-MXFP4 Linear method for vLLM.

The implementation deliberately keeps each source Linear's permutation and
residual representation.  This matters for Qwen-family fused QKV and gate-up
layers: a single shared input reorder would silently change LoDiQ semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.utils import direct_register_custom_op

from lodiq.backend.mxfp4 import mxfp4_scales_to_cutlass
from lodiq.backend.fp4 import compute_nvfp4_global_scale, nvfp4_qdq_lastdim, nvfp4_scales_to_blocked, nvfp4_weight_group_dequant
from lodiq.backend.nvfp4 import _NATIVE_INPUT_WIDTHS, _native_extension, native_nvfp4_available


def _cutlass_reorder_quantize(
    x: torch.Tensor,
    permutation: torch.Tensor,
    residual_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run LoDiQ's native SM120 preprocessing through a traceable vLLM op."""
    from lodiq import _lodiq_mxfp4_cutlass

    return _lodiq_mxfp4_cutlass.reorder_quantize(x, permutation, residual_features)


def _cutlass_reorder_quantize_fake(
    x: torch.Tensor,
    permutation: torch.Tensor,
    residual_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del permutation
    rows = x.shape[0]
    width = x.shape[1] + residual_features
    packed = torch.empty(
        (rows, width // 2),
        dtype=torch.uint8,
        device=x.device,
    )
    # Match scale_buffer_bytes() in the native binding so Dynamo can plan the
    # real symbolic output instead of treating the CUTLASS scale buffer as an
    # empty opaque tensor.
    padded_rows = ((rows + 127) // 128) * 128
    groups = width // 32
    padded_groups = ((groups + 3) // 4) * 4
    scales = torch.empty(
        (padded_rows * padded_groups,), dtype=torch.uint8, device=x.device
    )
    return packed, scales


def _cutlass_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize identity-layout MXFP4 activations without permutation gather."""
    from lodiq import _lodiq_mxfp4_cutlass

    return _lodiq_mxfp4_cutlass.quantize(x)


def _cutlass_quantize_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    packed = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    padded_rows = ((rows + 127) // 128) * 128
    groups = width // 32
    padded_groups = ((groups + 3) // 4) * 4
    scales = torch.empty(
        (padded_rows * padded_groups,), dtype=torch.uint8, device=x.device
    )
    return packed, scales


def _cutlass_mxfp4_matmul(
    packed_x: torch.Tensor,
    packed_w: torch.Tensor,
    scales_x: torch.Tensor,
    scales_w: torch.Tensor,
) -> torch.Tensor:
    """Run the native SM120 CUTLASS MXFP4 GEMM through a traceable vLLM op."""
    from lodiq import _lodiq_mxfp4_cutlass

    return _lodiq_mxfp4_cutlass.matmul(packed_x, packed_w, scales_x, scales_w)


def _cutlass_mxfp4_matmul_fake(
    packed_x: torch.Tensor,
    packed_w: torch.Tensor,
    scales_x: torch.Tensor,
    scales_w: torch.Tensor,
) -> torch.Tensor:
    del scales_x, scales_w
    return torch.empty(
        (packed_x.shape[0], packed_w.shape[0]),
        dtype=torch.bfloat16,
        device=packed_x.device,
    )


def _native_nvfp4_reorder_quantize(
    x: torch.Tensor,
    permutation: torch.Tensor,
    residual_features: int,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run LoDiQ's SM120 NVFP4 preprocessing through a traceable vLLM op."""
    if _native_extension is None:
        raise RuntimeError("LoDiQ NVFP4 native extension is unavailable")
    return _native_extension.reorder_quantize_x_scaled(
        x, permutation, residual_features, input_scale
    )


def _native_nvfp4_reorder_quantize_fake(
    x: torch.Tensor,
    permutation: torch.Tensor,
    residual_features: int,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del permutation, input_scale
    rows = x.shape[0]
    width = x.shape[1] + residual_features
    packed = torch.empty(
        (rows, width // 2), dtype=torch.uint8, device=x.device
    )
    # Match scale_buffer_bytes() in the native binding.  The kernel retains
    # one guard tile even when the row count is an exact multiple of 128.
    scale_bytes = ((rows // 128) + 1) * 128 * width // 16
    scales = torch.empty((scale_bytes,), dtype=torch.uint8, device=x.device)
    return packed, scales


def _native_nvfp4_quantize(
    x: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize identity-layout NVFP4 activations without permutation gather."""
    if _native_extension is None:
        raise RuntimeError("LoDiQ NVFP4 native extension is unavailable")
    return _native_extension.quantize_x_scaled(x, input_scale)


def _native_nvfp4_quantize_fake(
    x: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del input_scale
    rows, width = x.shape
    packed = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scale_bytes = ((rows // 128) + 1) * 128 * width // 16
    scales = torch.empty((scale_bytes,), dtype=torch.uint8, device=x.device)
    return packed, scales


def _native_nvfp4_global_scale(x: torch.Tensor) -> torch.Tensor:
    if _native_extension is None:
        raise RuntimeError("LoDiQ NVFP4 native extension is unavailable")
    return (_native_extension.compute_global_amax(x) / 2688.0).clamp(min=1.0e-8)


def _native_nvfp4_global_scale_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty((), dtype=torch.float32, device=x.device)


def _native_nvfp4_matmul(
    packed_x: torch.Tensor,
    packed_w: torch.Tensor,
    scales_x: torch.Tensor,
    scales_w: torch.Tensor,
    output_scale: torch.Tensor,
) -> torch.Tensor:
    """Run the SM120 NVFP4 GEMM through a traceable vLLM op."""
    if _native_extension is None:
        raise RuntimeError("LoDiQ NVFP4 native extension is unavailable")
    return _native_extension.matmul(
        packed_x, packed_w, scales_x, scales_w, output_scale
    )


def _native_nvfp4_matmul_fake(
    packed_x: torch.Tensor,
    packed_w: torch.Tensor,
    scales_x: torch.Tensor,
    scales_w: torch.Tensor,
    output_scale: torch.Tensor,
) -> torch.Tensor:
    del scales_x, scales_w, output_scale
    return torch.empty(
        (packed_x.shape[0], packed_w.shape[0]),
        dtype=torch.bfloat16,
        device=packed_x.device,
    )


direct_register_custom_op(
    op_name="lodiq_mxfp4_reorder_quantize",
    op_func=_cutlass_reorder_quantize,
    fake_impl=_cutlass_reorder_quantize_fake,
)
direct_register_custom_op(
    op_name="lodiq_mxfp4_quantize",
    op_func=_cutlass_quantize,
    fake_impl=_cutlass_quantize_fake,
)
direct_register_custom_op(
    op_name="lodiq_mxfp4_matmul",
    op_func=_cutlass_mxfp4_matmul,
    fake_impl=_cutlass_mxfp4_matmul_fake,
)
direct_register_custom_op(
    op_name="lodiq_nvfp4_global_scale",
    op_func=_native_nvfp4_global_scale,
    fake_impl=_native_nvfp4_global_scale_fake,
)
direct_register_custom_op(
    op_name="lodiq_nvfp4_reorder_quantize",
    op_func=_native_nvfp4_reorder_quantize,
    fake_impl=_native_nvfp4_reorder_quantize_fake,
)
direct_register_custom_op(
    op_name="lodiq_nvfp4_quantize",
    op_func=_native_nvfp4_quantize,
    fake_impl=_native_nvfp4_quantize_fake,
)
direct_register_custom_op(
    op_name="lodiq_nvfp4_matmul",
    op_func=_native_nvfp4_matmul,
    fake_impl=_native_nvfp4_matmul_fake,
)
_lodiq_mxfp4_reorder_quantize = torch.ops.vllm.lodiq_mxfp4_reorder_quantize
_lodiq_mxfp4_quantize = torch.ops.vllm.lodiq_mxfp4_quantize
_lodiq_mxfp4_matmul = torch.ops.vllm.lodiq_mxfp4_matmul
_lodiq_nvfp4_global_scale = torch.ops.vllm.lodiq_nvfp4_global_scale
_lodiq_nvfp4_reorder_quantize = torch.ops.vllm.lodiq_nvfp4_reorder_quantize
_lodiq_nvfp4_quantize = torch.ops.vllm.lodiq_nvfp4_quantize
_lodiq_nvfp4_matmul = torch.ops.vllm.lodiq_nvfp4_matmul


@dataclass(frozen=True)
class ProjectionRecord:
    """Static metadata for one source Linear from ``lodiq_packed.json``."""

    name: str
    in_features: int
    out_features: int
    localized_channels: int
    group_size: int
    candidate_type: str
    perm: tuple[int, ...]
    identity_permutation: bool

    @classmethod
    def from_manifest(cls, name: str, record: dict[str, Any], quant_format: str) -> "ProjectionRecord":
        group_size = int(record["group_size"])
        localized = int(record.get("localized_channels", 0))
        candidate_type = str(record.get("candidate_type", "tail_only"))
        in_features = int(record["in_features"])
        expected_group = 32 if quant_format == "mxfp4" else 16
        if group_size != expected_group:
            raise ValueError(f"{name}: {quant_format} requires group_size={expected_group}")
        if localized < 0 or localized > in_features or localized % group_size:
            raise ValueError(f"{name}: invalid localized channel count {localized}")
        if candidate_type not in {"tail_only", "rc"}:
            raise ValueError(f"{name}: unsupported candidate type {candidate_type!r}")
        perm = tuple(int(value) for value in record["perm"])
        if len(perm) != in_features:
            raise ValueError(f"{name}: permutation width does not match in_features")
        return cls(
            name=name,
            in_features=in_features,
            out_features=int(record["out_features"]),
            localized_channels=localized,
            group_size=group_size,
            candidate_type=candidate_type,
            perm=perm,
            identity_permutation=all(index == value for index, value in enumerate(perm)),
        )

    @property
    def residual_features(self) -> int:
        return self.localized_channels if self.candidate_type == "rc" else 0

    @property
    def packed_width(self) -> int:
        return self.in_features + self.residual_features

class _ProjectionTensorStore(nn.Module):
    """Loads one packed tensor for one or several vLLM-fused projections."""

    def __init__(self, shapes: list[tuple[int, ...]], shard_ids: list[str | int | None], dtype=torch.uint8) -> None:
        super().__init__()
        self._index_by_shard = {
            shard: index for index, shard in enumerate(shard_ids) if shard is not None
        }
        self.values = nn.ParameterList(
            [nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False) for shape in shapes]
        )
        # vLLM's architecture-specific checkpoint loaders resolve named
        # parameters, not their parent modules.  Give every packed tensor the
        # store loader so fused QKV/gate-up mappings still supply ``shard_id``.
        for parameter in self.values:
            parameter.weight_loader = self.weight_loader

    def _index(self, shard_id: str | int | None) -> int:
        if len(self.values) == 1:
            if shard_id is not None and shard_id not in self._index_by_shard:
                raise ValueError(f"unexpected shard id {shard_id!r} for an unfused LoDiQ Linear")
            return 0
        try:
            return self._index_by_shard[shard_id]
        except KeyError as exc:
            raise ValueError(f"missing or unexpected fused shard id {shard_id!r}") from exc

    def weight_loader(
        self,
        _: nn.Module,
        loaded_weight: torch.Tensor,
        shard_id: str | int | None = None,
    ) -> None:
        target = self.values[self._index(shard_id)]
        if target.shape != loaded_weight.shape:
            raise ValueError(
                f"LoDiQ packed tensor shape mismatch: expected {tuple(target.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        target.data.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))

    def load_weights(self, weights):
        """Support AutoWeightsLoader for non-fused RowParallelLinear modules."""
        loaded: list[str] = []
        for name, weight in weights:
            if name:
                raise ValueError(f"unexpected nested LoDiQ tensor name {name!r}")
            self.weight_loader(self, weight, getattr(weight, "shard_id", None))
            loaded.append(name)
        return loaded


class LoDiQLinearMethod(QuantizeMethodBase):
    """Execute one or more independent LoDiQ packed projections.

    Tensor-parallel loading is intentionally rejected in this first adapter.
    A single projection maps to a normal vLLM Linear.  QKV and gate-up fused
    linears contain several projections and are concatenated in vLLM's expected
    output order after independently quantizing their shared input.
    """

    def __init__(
        self,
        records: list[ProjectionRecord],
        quant_format: str,
    ) -> None:
        if not records:
            raise ValueError("LoDiQLinearMethod requires at least one projection")
        self.records = records
        self.quant_format = quant_format

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del output_size, params_dtype, extra_weight_attrs
        if input_size_per_partition != input_size:
            raise NotImplementedError("LoDiQ vLLM adapter currently supports tensor_parallel_size=1 only")
        if len(output_partition_sizes) != len(self.records):
            raise ValueError(
                f"LoDiQ manifest/vLLM fusion mismatch: {len(self.records)} source projections "
                f"for {len(output_partition_sizes)} output partitions"
            )
        for record, partition_size in zip(self.records, output_partition_sizes):
            if record.in_features != input_size or record.out_features != partition_size:
                raise ValueError(
                    f"{record.name}: manifest shape ({record.out_features}, {record.in_features}) "
                    f"does not match vLLM partition ({partition_size}, {input_size})"
                )

        shard_ids: list[str | int | None]
        if len(self.records) == 1:
            shard_ids = [None]
        elif len(self.records) == 3:
            shard_ids = ["q", "k", "v"]
        elif len(self.records) == 2:
            shard_ids = [0, 1]
        else:
            raise ValueError("unsupported vLLM fused projection count")

        qweight_shapes = [
            (record.out_features, record.packed_width // 2) for record in self.records
        ]
        scale_shapes = [
            (record.out_features, record.packed_width // record.group_size)
            for record in self.records
        ]
        layer.add_module("qweight", _ProjectionTensorStore(qweight_shapes, shard_ids))
        scale_dtype = torch.uint8 if self.quant_format == "mxfp4" else torch.float8_e4m3fn
        layer.add_module("w_scale", _ProjectionTensorStore(scale_shapes, shard_ids, scale_dtype))
        if self.quant_format == "nvfp4":
            layer.add_module("global_scale", _ProjectionTensorStore([()] * len(self.records), shard_ids, torch.float32))
        permutation_dtype = (
            torch.int32 if self.quant_format == "mxfp4" else torch.int16
        )
        layer.register_buffer(
            "lodiq_perm",
            torch.stack(
                [
                    torch.tensor(record.perm, dtype=permutation_dtype)
                    for record in self.records
                ]
            ),
            persistent=False,
        )
        layer.lodiq_records = self.records

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if not hasattr(layer, "qweight") or not hasattr(layer, "w_scale"):
            raise RuntimeError("LoDiQ packed tensors were not allocated")
        if self.quant_format == "mxfp4":
            if torch.cuda.get_device_capability(layer.qweight.values[0].device) != (12, 0):
                raise RuntimeError("LoDiQ MXFP4 vLLM runtime requires an SM120 GPU")
        else:
            if not native_nvfp4_available(layer.qweight.values[0].device):
                raise RuntimeError("LoDiQ NVFP4 vLLM runtime requires an SM120 GPU")

        if self.quant_format == "mxfp4":
            # The checkpoint keeps portable natural-layout E8M0 scale bytes.
            # Convert the immutable weight scales once to CUTLASS' blocked layout.
            layer.lodiq_cutlass_w_scales = tuple(
                mxfp4_scales_to_cutlass(scale).contiguous()
                for scale in layer.w_scale.values
            )
        else:
            layer.lodiq_nvfp4_w_scales = tuple(
                nvfp4_scales_to_blocked(scale).view(torch.uint8).contiguous()
                for scale in layer.w_scale.values
            )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        original_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        outputs: list[torch.Tensor] = []
        for index, record in enumerate(layer.lodiq_records):
            perm = layer.lodiq_perm[index]
            if self.quant_format == "mxfp4":
                if record.identity_permutation and record.residual_features == 0:
                    packed_x, x_scales = _lodiq_mxfp4_quantize(x_2d.contiguous())
                else:
                    packed_x, x_scales = _lodiq_mxfp4_reorder_quantize(
                        x_2d.contiguous(), perm.contiguous(), record.residual_features
                    )
                outputs.append(_lodiq_mxfp4_matmul(
                    packed_x,
                    layer.qweight.values[index].contiguous(),
                    x_scales,
                    layer.lodiq_cutlass_w_scales[index],
                ))
            else:
                outputs.append(
                    self._nvfp4_apply(
                        record,
                        x_2d,
                        perm,
                        layer.qweight.values[index],
                        layer.w_scale.values[index],
                        layer.lodiq_nvfp4_w_scales[index],
                        layer.global_scale.values[index],
                    )
                )
        output = torch.cat(outputs, dim=-1)
        # vLLM supplies one already-fused bias vector for QKV/gate-up modules.
        # Add it after concatenating the independently quantized projections.
        if bias is not None:
            output = output + bias.to(device=output.device, dtype=output.dtype)
        return output.view(*original_shape[:-1], -1)

    @staticmethod
    def _nvfp4_apply(
        record, x, perm, qweight, w_scale, blocked_w_scale, global_scale
    ):
        augmented = record.packed_width
        # Device/extension support is validated once after weight loading.
        # Keep the compiled forward free of environment and device queries so
        # vLLM's Dynamo backend sees only tensor operations and static shapes.
        native = (
            _native_extension is not None
            and record.in_features in _NATIVE_INPUT_WIDTHS
            and record.out_features % 128 == 0
            and augmented % 128 == 0
        )
        if native:
            alpha = _lodiq_nvfp4_global_scale(x)
            if record.identity_permutation and record.residual_features == 0:
                packed_x, x_scales = _lodiq_nvfp4_quantize(x, alpha)
            else:
                packed_x, x_scales = _lodiq_nvfp4_reorder_quantize(
                    x, perm.contiguous(), record.residual_features, alpha
                )
            return _lodiq_nvfp4_matmul(
                packed_x,
                qweight,
                x_scales,
                blocked_w_scale,
                (alpha * global_scale).contiguous(),
            )
        alpha = compute_nvfp4_global_scale(x)
        normalized = (x.float() / alpha).to(torch.bfloat16).contiguous()
        x_perm = normalized if record.identity_permutation else normalized.index_select(-1, perm)
        primary = nvfp4_qdq_lastdim(x_perm, record.group_size, global_scale=torch.ones_like(alpha), out_dtype=torch.bfloat16)
        if record.residual_features:
            split = record.in_features - record.residual_features
            residual = nvfp4_qdq_lastdim(x_perm[:, split:] - primary[:, split:], record.group_size, global_scale=torch.ones_like(alpha), out_dtype=torch.bfloat16)
            tail = torch.stack((primary[:, split:].unflatten(1, (-1, record.group_size)), residual.unflatten(1, (-1, record.group_size))), dim=2).flatten(1)
            primary = torch.cat((primary[:, :split], tail), dim=1)
        weight = nvfp4_weight_group_dequant(qweight, w_scale, global_scale, record.group_size, out_dtype=torch.bfloat16)
        return F.linear((primary * alpha).to(torch.bfloat16), weight)
