"""Convert a packed LoDiQ checkpoint into an out-of-tree vLLM load directory.

The conversion is copy-on-write.  It never changes the source checkpoint and
does not duplicate the BF16 base shard: only LoDiQ's packed tensors are renamed
from the standalone manifest keys to the HF names that vLLM maps into fused
QKV/gate-up modules.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

from lodiq.models.packed import (
    PACKED_METADATA,
    PACKED_WEIGHTS,
    RTN_METADATA,
    RTN_WEIGHTS,
)

def convert_checkpoint(source: Path, output: Path) -> None:
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output}")
    candidates = [
        ("lodiq", source / PACKED_METADATA, source / PACKED_WEIGHTS),
        ("rtn", source / RTN_METADATA, source / RTN_WEIGHTS),
    ]
    present = [
        candidate
        for candidate in candidates
        if candidate[1].is_file() or candidate[2].is_file()
    ]
    if len(present) != 1:
        raise FileNotFoundError(
            "source must contain exactly one complete LoDiQ or RTN packed checkpoint"
        )
    kind, metadata_path, weights_path = present[0]
    if not metadata_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete {kind} packed checkpoint")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    quant_format = str(metadata.get("quant_format", ""))
    if quant_format not in {"mxfp4", "nvfp4"}:
        raise ValueError("LoDiQ vLLM converter supports MXFP4 or NVFP4 checkpoints only")

    output.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name in {
            PACKED_METADATA,
            PACKED_WEIGHTS,
            RTN_METADATA,
            RTN_WEIGHTS,
        }:
            continue
        destination = output / entry.name
        if entry.is_dir():
            shutil.copytree(entry, destination)
        else:
            shutil.copy2(entry, destination)

    packed = load_file(str(weights_path), device="cpu")
    converted = {}
    # vLLM's native Qwen loaders enumerate parameters rather than arbitrary
    # child modules.  Each projection tensor therefore uses the name of the
    # corresponding ``_ProjectionTensorStore.values[0]`` parameter.  For
    # fused QKV/gate-up modules, vLLM rewrites the source projection prefix
    # and supplies its shard identifier to this parameter's weight loader.
    parameter_suffix = ".values.0"
    vllm_modules = {}
    for module_name, record in metadata["modules"].items():
        vllm_record = dict(record)
        if kind == "rtn":
            # The standalone RTN runtime applies no input permutation and has
            # no localized or residual channels.  Materialize those invariants
            # in the common vLLM manifest rather than changing RTN semantics.
            in_features = int(record["in_features"])
            vllm_record.update(
                {
                    "perm": list(range(in_features)),
                    "localized_channels": 0,
                    "candidate_type": "tail_only",
                }
            )
        vllm_modules[module_name] = vllm_record
        key = str(record["key"])
        converted[f"{module_name}.qweight{parameter_suffix}"] = packed[
            f"{key}.qweight"
        ].contiguous()
        if quant_format == "mxfp4":
            converted[f"{module_name}.w_scale{parameter_suffix}"] = packed[
                f"{key}.scales"
            ].contiguous()
        else:
            converted[f"{module_name}.w_scale{parameter_suffix}"] = packed[
                f"{key}.block_scales"
            ].contiguous()
            converted[f"{module_name}.global_scale{parameter_suffix}"] = packed[
                f"{key}.global_scale"
            ].contiguous()
        bias_key = record.get("bias_key")
        if bias_key is not None:
            converted[f"{module_name}.bias"] = packed[str(bias_key)].contiguous()
    save_file(converted, str(output / "lodiq_vllm.safetensors"))
    (output / "lodiq_vllm.json").write_text(
        json.dumps(
            {
                "format": f"lodiq_vllm_{quant_format}_v1",
                "quant_format": quant_format,
                "source_kind": kind,
                "modules": vllm_modules,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="packed LoDiQ checkpoint directory")
    parser.add_argument("output", type=Path, help="new vLLM-ready checkpoint directory")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.output)


if __name__ == "__main__":
    main()
