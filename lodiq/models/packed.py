"""Runtime loader for complete, self-contained LoDiQ 4-bit checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from lodiq.backend.e8m0 import fp32_scales_to_e8m0
from lodiq.backend.int4 import INT4QuantLinear
from lodiq.backend.mxfp4 import RCMXFP4Linear, MXFP4QuantLinear
from lodiq.backend.nvfp4 import NVFP4QuantLinear

PACKED_METADATA = "lodiq_packed.json"
PACKED_WEIGHTS = "lodiq_packed.safetensors"
RTN_METADATA = "lodiq_packed_rtn.json"
RTN_WEIGHTS = "lodiq_packed_rtn.safetensors"


class PermutedMXFP4QuantLinear(RCMXFP4Linear):
    """Tail-only MXFP4 linear with the calibrated input-channel permutation."""

    def __init__(self, *args, perm: torch.Tensor, **kwargs):
        super().__init__(*args, residual_features=0, **kwargs)
        self.perm.copy_(perm.detach().to(device=self.perm.device, dtype=torch.long))


def _module_parent(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def _make_linear(
    linear: nn.Linear,
    record: dict[str, object],
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    target_device: torch.device | None = None,
    saved_bias: torch.Tensor | None = None,
) -> nn.Module:
    group_size = int(record["group_size"])
    if group_size != 32:
        raise ValueError(f"LoDiQ MXFP4 runtime requires group_size=32, got {group_size}")
    device = target_device or linear.weight.device
    if device.type == "meta":
        device = torch.device("cpu")
    candidate_type = str(record.get("candidate_type", "tail_only"))
    perm = torch.tensor(record["perm"], device=device, dtype=torch.long)
    common = dict(
        in_features=int(record["in_features"]),
        out_features=int(record["out_features"]),
        bias=bool(record.get("has_bias", linear.bias is not None)),
        group_size=group_size,
        scale_fmt="ue8m0",
        device=device,
    )
    if candidate_type == "tail_only":
        qlinear: nn.Module = PermutedMXFP4QuantLinear(**common, perm=perm)
    elif candidate_type == "rc":
        qlinear = RCMXFP4Linear(
            **common,
            residual_features=int(record["localized_channels"]),
        )
        qlinear.perm.copy_(perm)
    else:
        raise ValueError(f"Unsupported LoDiQ candidate type: {candidate_type!r}")
    qlinear.qweight.data.copy_(qweight.to(device=device, dtype=torch.uint8))
    if scales.dtype != torch.uint8:
        scales = fp32_scales_to_e8m0(scales)
    qlinear.w_scale.data.copy_(scales.to(device=device, dtype=torch.uint8))
    if qlinear.bias is not None:
        if saved_bias is not None:
            qlinear.bias.data.copy_(saved_bias.to(device=device, dtype=torch.bfloat16))
        elif linear.bias is not None and not linear.bias.is_meta:
            qlinear.bias.data.copy_(linear.bias.detach().to(device=device, dtype=torch.bfloat16))
        else:
            raise RuntimeError("Packed checkpoint declares a bias but does not contain one")
    return qlinear


def _make_rtn_linear(
    linear: nn.Linear,
    record: dict[str, object],
    qweight,
    scales,
    *,
    target_device: torch.device | None = None,
    saved_bias: torch.Tensor | None = None,
) -> nn.Module:
    group_size = int(record["group_size"])
    device = target_device or linear.weight.device
    if device.type == "meta":
        device = torch.device("cpu")
    qlinear = MXFP4QuantLinear(
        in_features=int(record["in_features"]),
        out_features=int(record["out_features"]),
        bias=bool(record.get("has_bias", linear.bias is not None)),
        group_size=group_size,
        scale_fmt="ue8m0",
        device=device,
    )
    qlinear.qweight.data.copy_(qweight.to(device=device, dtype=torch.uint8))
    if scales.dtype != torch.uint8:
        scales = fp32_scales_to_e8m0(scales)
    qlinear.w_scale.data.copy_(scales.to(device=device, dtype=torch.uint8))
    if qlinear.bias is not None:
        if saved_bias is not None:
            qlinear.bias.data.copy_(saved_bias.to(device=device, dtype=torch.bfloat16))
        elif linear.bias is not None and not linear.bias.is_meta:
            qlinear.bias.data.copy_(linear.bias.detach().to(device=device, dtype=torch.bfloat16))
        else:
            raise RuntimeError("Packed RTN checkpoint declares a bias but does not contain one")
    return qlinear


def _copy_bias(
    qlinear: nn.Module,
    linear: nn.Linear,
    saved_bias: torch.Tensor | None,
    *,
    device: torch.device,
) -> None:
    if qlinear.bias is None:
        return
    if saved_bias is not None:
        qlinear.bias.copy_(saved_bias.to(device=device, dtype=torch.bfloat16))
    elif linear.bias is not None and not linear.bias.is_meta:
        qlinear.bias.copy_(linear.bias.detach().to(device=device, dtype=torch.bfloat16))
    else:
        raise RuntimeError("Packed checkpoint declares a bias but does not contain one")


def _make_nvfp4_linear(
    linear: nn.Linear,
    record: dict[str, object],
    qweight: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    lodiq_candidate: bool,
    target_device: torch.device | None = None,
    saved_bias: torch.Tensor | None = None,
) -> nn.Module:
    group_size = int(record["group_size"])
    if group_size != 16:
        raise ValueError(f"LoDiQ NVFP4 runtime requires group_size=16, got {group_size}")
    device = target_device or linear.weight.device
    if device.type == "meta":
        device = torch.device("cpu")
    candidate_type = str(record.get("candidate_type", "tail_only"))
    if candidate_type not in {"tail_only", "rc"}:
        raise ValueError(f"Unsupported LoDiQ candidate type: {candidate_type!r}")
    if lodiq_candidate:
        perm = torch.tensor(record["perm"], device=device, dtype=torch.long)
        residual_features = int(record["localized_channels"]) if candidate_type == "rc" else 0
    else:
        perm = torch.arange(int(record["in_features"]), device=device, dtype=torch.long)
        residual_features = 0
    qlinear = NVFP4QuantLinear(
        int(record["in_features"]),
        int(record["out_features"]),
        bias=bool(record.get("has_bias", linear.bias is not None)),
        group_size=group_size,
        perm=perm,
        residual_features=residual_features,
        device=device,
    )
    qlinear.qweight.copy_(qweight.to(device=device, dtype=torch.uint8))
    qlinear.w_scale.copy_(block_scales.to(device=device, dtype=torch.float8_e4m3fn))
    qlinear.global_scale.copy_(global_scale.to(device=device, dtype=torch.float32))
    _copy_bias(qlinear, linear, saved_bias, device=device)
    return qlinear


def _make_int4_linear(
    linear: nn.Linear,
    record: dict[str, object],
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    lodiq_candidate: bool,
    target_device: torch.device | None = None,
    saved_bias: torch.Tensor | None = None,
) -> nn.Module:
    group_size = int(record["group_size"])
    if group_size != 128:
        raise ValueError(f"LoDiQ INT4 runtime requires group_size=128, got {group_size}")
    device = target_device or linear.weight.device
    if device.type == "meta":
        device = torch.device("cpu")
    candidate_type = str(record.get("candidate_type", "tail_only"))
    if candidate_type not in {"tail_only", "rc"}:
        raise ValueError(f"Unsupported LoDiQ candidate type: {candidate_type!r}")
    in_features = int(record["in_features"])
    if lodiq_candidate:
        perm = torch.tensor(record["perm"], device=device, dtype=torch.long)
        residual_features = int(record["localized_channels"]) if candidate_type == "rc" else 0
    else:
        perm = torch.arange(in_features, device=device, dtype=torch.long)
        residual_features = 0
    qlinear = INT4QuantLinear(
        in_features,
        int(record["out_features"]),
        bias=bool(record.get("has_bias", linear.bias is not None)),
        group_size=group_size,
        perm=perm,
        residual_features=residual_features,
        device=device,
    )
    qlinear.qweight.data.copy_(qweight.to(device=device, dtype=torch.uint8))
    qlinear.w_scale.data.copy_(scales.to(device=device, dtype=torch.float32))
    _copy_bias(qlinear, linear, saved_bias, device=device)
    return qlinear


def _metadata_quant_format(metadata: dict[str, object], kind: str, metadata_path: Path) -> str:
    value = str(metadata.get("quant_format", ""))
    legacy = {
        "lodiq_packed_mxfp4_v1": "mxfp4",
        "lodiq_packed_rtn_mxfp4_v1": "mxfp4",
    }
    value = value or legacy.get(str(metadata.get("format")), "")
    expected = f"lodiq_packed_{'' if kind == 'lodiq' else 'rtn_'}{value}_v1"
    if value not in {"mxfp4", "nvfp4", "int4"} or metadata.get("format") != expected:
        raise RuntimeError(f"Unsupported LoDiQ packed format in {metadata_path}")
    return value


@torch.no_grad()
def attach_packed_lodiq(model: nn.Module, model_dir: Path, *, target_device: torch.device | None = None) -> int:
    """Replace eligible source linears with packed LoDiQ runtime modules."""
    metadata_path = model_dir / PACKED_METADATA
    weights_path = model_dir / PACKED_WEIGHTS
    if not metadata_path.is_file() and not weights_path.is_file():
        return 0
    if not metadata_path.is_file() or not weights_path.is_file():
        raise RuntimeError(f"Incomplete LoDiQ packed checkpoint in {model_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    quant_format = _metadata_quant_format(metadata, "lodiq", metadata_path)
    packed_state = load_file(str(weights_path), device="cpu")
    loaded = 0
    for name, record in (metadata.get("modules") or {}).items():
        parent, child_name = _module_parent(model, name)
        linear = getattr(parent, child_name)
        if not isinstance(linear, nn.Linear):
            raise RuntimeError(f"Packed target {name} is not nn.Linear")
        key = str(record["key"])
        bias_key = record.get("bias_key")
        saved_bias = packed_state[str(bias_key)] if bias_key is not None else None
        if str(record.get("quant_format", quant_format)) != quant_format:
            raise RuntimeError(f"Packed module {name} does not match checkpoint quant format")
        if quant_format == "mxfp4":
            replacement = _make_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.scales"],
                target_device=target_device,
                saved_bias=saved_bias,
            )
        elif quant_format == "nvfp4":
            replacement = _make_nvfp4_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.block_scales"],
                packed_state[f"{key}.global_scale"],
                lodiq_candidate=True,
                target_device=target_device,
                saved_bias=saved_bias,
            )
        else:
            replacement = _make_int4_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.scales"],
                lodiq_candidate=True,
                target_device=target_device,
                saved_bias=saved_bias,
            )
        setattr(parent, child_name, replacement)
        loaded += 1
    return loaded


@torch.no_grad()
def attach_packed_checkpoint(model: nn.Module, model_dir: Path, *, target_device: torch.device | None = None) -> int:
    """Load a LoDiQ or RTN checkpoint in a supported 4-bit format."""
    lodiq_meta = model_dir / PACKED_METADATA
    lodiq_weights = model_dir / PACKED_WEIGHTS
    rtn_meta = model_dir / RTN_METADATA
    rtn_weights = model_dir / RTN_WEIGHTS
    present = [("lodiq", lodiq_meta, lodiq_weights), ("rtn", rtn_meta, rtn_weights)]
    present = [(kind, meta, weights) for kind, meta, weights in present if meta.is_file() or weights.is_file()]
    if not present:
        return 0
    if len(present) != 1:
        raise RuntimeError(f"Multiple LoDiQ packed formats found in {model_dir}")
    kind, metadata_path, weights_path = present[0]
    if not metadata_path.is_file() or not weights_path.is_file():
        raise RuntimeError(f"Incomplete LoDiQ {kind} checkpoint in {model_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    quant_format = _metadata_quant_format(metadata, kind, metadata_path)
    packed_state = load_file(str(weights_path), device="cpu")
    loaded = 0
    for name, record in (metadata.get("modules") or {}).items():
        parent, child_name = _module_parent(model, name)
        linear = getattr(parent, child_name)
        if not isinstance(linear, nn.Linear):
            raise RuntimeError(f"Packed target {name} is not nn.Linear")
        key = str(record["key"])
        bias_key = record.get("bias_key")
        saved_bias = packed_state[str(bias_key)] if bias_key is not None else None
        if str(record.get("quant_format", quant_format)) != quant_format:
            raise RuntimeError(f"Packed module {name} does not match checkpoint quant format")
        if quant_format == "nvfp4":
            replacement = _make_nvfp4_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.block_scales"],
                packed_state[f"{key}.global_scale"],
                lodiq_candidate=kind == "lodiq",
                target_device=target_device,
                saved_bias=saved_bias,
            )
        elif quant_format == "int4":
            replacement = _make_int4_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.scales"],
                lodiq_candidate=kind == "lodiq",
                target_device=target_device,
                saved_bias=saved_bias,
            )
        elif kind == "lodiq":
            replacement = _make_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.scales"],
                target_device=target_device,
                saved_bias=saved_bias,
            )
        else:
            replacement = _make_rtn_linear(
                linear,
                record,
                packed_state[f"{key}.qweight"],
                packed_state[f"{key}.scales"],
                target_device=target_device,
                saved_bias=saved_bias,
            )
        setattr(parent, child_name, replacement)
        loaded += 1
    return loaded
