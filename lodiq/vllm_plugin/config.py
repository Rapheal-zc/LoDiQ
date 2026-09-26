"""vLLM quantization configuration for a converted LoDiQ checkpoint."""

from __future__ import annotations

from typing import Any

import torch

from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from .linear import LoDiQLinearMethod, ProjectionRecord


@register_quantization_config("lodiq")
class LoDiQConfig(QuantizationConfig):
    """Configuration read from ``lodiq_vllm.json``.

    The manifest keeps LoDiQ's original HF Linear names.  vLLM fuses Q/K/V and
    gate/up projections, so this class resolves one vLLM Linear prefix to the
    one or more source projections whose packed tensors it must execute.
    """

    def __init__(self, modules: dict[str, dict[str, Any]], quant_format: str) -> None:
        if quant_format not in {"mxfp4", "nvfp4"}:
            raise ValueError(
                "LoDiQ vLLM supports MXFP4 or NVFP4; "
                f"received {quant_format!r}."
            )
        self.modules = {
            name: ProjectionRecord.from_manifest(name, record, quant_format)
            for name, record in modules.items()
        }
        self.quant_format = quant_format

    @classmethod
    def get_name(cls) -> str:
        return "lodiq"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # The packed runtime targets Blackwell MXFP4 kernels.
        return 120

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["lodiq_vllm.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LoDiQConfig":
        modules = config.get("modules")
        if not isinstance(modules, dict) or not modules:
            raise ValueError("lodiq_vllm.json must contain a non-empty modules mapping")
        return cls(modules=modules, quant_format=str(config.get("quant_format", "")))

    def _source_names(self, prefix: str) -> list[str]:
        if prefix in self.modules:
            return [prefix]

        fused_suffixes = {
            ".qkv_proj": (".q_proj", ".k_proj", ".v_proj"),
            ".gate_up_proj": (".gate_proj", ".up_proj"),
        }
        for fused_suffix, source_suffixes in fused_suffixes.items():
            if prefix.endswith(fused_suffix):
                root = prefix[: -len(fused_suffix)]
                source_names = [root + suffix for suffix in source_suffixes]
                if all(name in self.modules for name in source_names):
                    return source_names
        return []

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if not isinstance(layer, LinearBase):
            return None
        source_names = self._source_names(prefix)
        if not source_names:
            return None
        return LoDiQLinearMethod(
            [self.modules[name] for name in source_names],
            self.quant_format,
        )
