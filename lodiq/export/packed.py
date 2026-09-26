"""Materialize complete LoDiQ 4-bit checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.dynamic_module_utils import custom_object_save

from lodiq.backend.e8m0 import fp32_scales_to_e8m0
from lodiq.backend.fp4 import fp4_weight_group_quant
from lodiq.backend.fp4 import nvfp4_weight_group_quant
from lodiq.backend.int4 import int4_weight_group_quant
from lodiq.method import FakeQuantRCLinear
from lodiq.models.packed import PACKED_METADATA, PACKED_WEIGHTS, RTN_METADATA, RTN_WEIGHTS
from lodiq.quantization import get_quant_format_spec


def _packed_weight(module: FakeQuantRCLinear) -> torch.Tensor:
    w_perm = module.weight.detach().index_select(1, module.perm).float()
    if module.candidate_type == "tail_only":
        return torch.cat((w_perm[:, : module.split], module.primary_weight.detach().float()), dim=1)
    if module.candidate_type != "rc":
        raise ValueError("LoDiQ export supports only tail_only and rc parameterizations")
    primary = module.primary_weight.detach().float()
    residual = module.residual_weight.detach().float()
    tail = torch.stack(
        (
            primary.unflatten(1, (-1, module.group_size)),
            residual.unflatten(1, (-1, module.group_size)),
        ),
        dim=2,
    ).flatten(1)
    return torch.cat((w_perm[:, : module.split], tail), dim=1)


def _pack_weight_state(
    state: dict[str, torch.Tensor],
    key: str,
    weight: torch.Tensor,
    *,
    quant_format: str,
    group_size: int,
    global_scale: torch.Tensor | None = None,
) -> None:
    if quant_format == "mxfp4":
        qweight, scales = fp4_weight_group_quant(weight, group_size=group_size)
        state[f"{key}.qweight"] = qweight.detach().cpu().contiguous()
        state[f"{key}.scales"] = fp32_scales_to_e8m0(scales).detach().cpu().contiguous()
        return
    if quant_format == "nvfp4":
        qweight, block_scales, selected_global_scale = nvfp4_weight_group_quant(
            weight,
            group_size=group_size,
            global_scale=global_scale,
        )
        state[f"{key}.qweight"] = qweight.detach().cpu().contiguous()
        state[f"{key}.block_scales"] = block_scales.detach().cpu().contiguous()
        state[f"{key}.global_scale"] = selected_global_scale.detach().cpu().contiguous()
        return
    if quant_format == "int4":
        qweight, scales = int4_weight_group_quant(weight, group_size=group_size)
        state[f"{key}.qweight"] = qweight.detach().cpu().contiguous()
        state[f"{key}.scales"] = scales.detach().cpu().contiguous()
        return
    raise ValueError(f"Unsupported packed quant format: {quant_format}")


@torch.no_grad()
def export_packed_lodiq(model, tokenizer, output_dir: Path) -> int:
    """Write a complete HF-compatible LoDiQ 4-bit checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=False)
    packed_state: dict[str, torch.Tensor] = {}
    modules: dict[str, dict[str, object]] = {}
    wrapped_prefixes: list[str] = []
    quant_format: str | None = None

    for name, module in model.named_modules():
        if not isinstance(module, FakeQuantRCLinear):
            continue
        if quant_format is None:
            quant_format = module.quant_format
        elif module.quant_format != quant_format:
            raise ValueError("All LoDiQ candidates must use one quant format")
        weight = _packed_weight(module)
        key = name.replace(".", "__")
        _pack_weight_state(
            packed_state,
            key,
            weight,
            quant_format=module.quant_format,
            group_size=module.group_size,
            global_scale=(
                module.weight_global_scale
                if module.quant_format == "nvfp4"
                else None
            ),
        )
        bias_key = None
        if module.bias is not None:
            bias_key = f"{key}.bias"
            packed_state[bias_key] = module.bias.detach().cpu().contiguous()
        modules[name] = {
            "key": key,
            "in_features": module.in_features,
            "out_features": module.out_features,
            "localized_channels": module.localized_channels,
            "group_size": module.group_size,
            "quant_format": module.quant_format,
            "perm": module.perm.detach().cpu().tolist(),
            "candidate_type": module.candidate_type,
            "has_bias": module.bias is not None,
            "bias_key": bias_key,
        }
        wrapped_prefixes.append(name + ".")

    if not modules:
        raise RuntimeError("No LoDiQ candidate modules found for packed export")
    assert quant_format is not None

    base_state = {
        name: value.detach().cpu().contiguous().clone()
        for name, value in model.state_dict().items()
        if not any(name.startswith(prefix) for prefix in wrapped_prefixes)
    }
    save_file(base_state, str(output_dir / "model.safetensors"))
    save_file(packed_state, str(output_dir / PACKED_WEIGHTS))
    if getattr(model, "_auto_class", None) is not None:
        custom_object_save(model, output_dir, config=model.config)
    model.config.save_pretrained(output_dir)
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / PACKED_METADATA).write_text(
        json.dumps(
            {
                "format": f"lodiq_packed_{quant_format}_v1",
                "quant_format": quant_format,
                "modules": modules,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(modules)


@torch.no_grad()
def export_packed_rtn(model, tokenizer, output_dir: Path, *, quant_format: str = "mxfp4") -> int:
    """Write the common 4-bit round-to-nearest baseline as a complete checkpoint."""
    quant_spec = get_quant_format_spec(quant_format)
    output_dir.mkdir(parents=True, exist_ok=False)
    packed_state: dict[str, torch.Tensor] = {}
    modules: dict[str, dict[str, object]] = {}
    prefixes: list[str] = []
    for name, module in model.named_modules():
        # Keep the vocabulary projection in its source precision.  This matches
        # the RTN baseline used by the training code and avoids materializing
        # prohibitively large temporary tensors for large vocabularies.
        if name == "lm_head":
            continue
        if not isinstance(module, torch.nn.Linear) or module.in_features % quant_spec.group_size:
            continue
        key = name.replace(".", "__")
        _pack_weight_state(
            packed_state,
            key,
            module.weight.detach(),
            quant_format=quant_spec.name,
            group_size=quant_spec.group_size,
        )
        bias_key = None
        if module.bias is not None:
            bias_key = f"{key}.bias"
            packed_state[bias_key] = module.bias.detach().cpu().contiguous()
        modules[name] = {
            "key": key,
            "in_features": module.in_features,
            "out_features": module.out_features,
            "group_size": quant_spec.group_size,
            "quant_format": quant_spec.name,
            "has_bias": module.bias is not None,
            "bias_key": bias_key,
        }
        prefixes.append(name + ".")
    if not modules:
        raise RuntimeError("No eligible Linear modules found for RTN export")
    base_state = {
        name: value.detach().cpu().contiguous().clone()
        for name, value in model.state_dict().items()
        if not any(name.startswith(prefix) for prefix in prefixes)
    }
    save_file(base_state, str(output_dir / "model.safetensors"))
    save_file(packed_state, str(output_dir / RTN_WEIGHTS))
    if getattr(model, "_auto_class", None) is not None:
        custom_object_save(model, output_dir, config=model.config)
    model.config.save_pretrained(output_dir)
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / RTN_METADATA).write_text(
        json.dumps(
            {
                "format": f"lodiq_packed_rtn_{quant_spec.name}_v1",
                "quant_format": quant_spec.name,
                "modules": modules,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(modules)
