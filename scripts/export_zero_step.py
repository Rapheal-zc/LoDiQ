"""Export an exact LoDiQ initialization without creating an optimizer.

This is deliberately separate from ``scripts/train.py``: ``--steps 0`` in the
training entry point means "train for epochs", whereas this program must
perform strictly zero optimizer steps for the paper's zero-step ablation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch

from lodiq.export.packed import export_packed_lodiq
from lodiq.method import FakeQuantRCLinear, inject_lodiq_linears
from lodiq.models.runtime import load_causal_lm, load_tokenizer, pick_dtype, prepare_model_for_hf_save
from lodiq.quantization import get_quant_format_spec


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_json(payload))


def _load_layout_source(path: Path) -> tuple[dict[str, dict[str, object]], str, int, int, str]:
    """Load the fixed K-channel layout from its artifact or an exact packed export.

    A packed LoDiQ checkpoint persists the applied ``perm`` and localized width
    for every candidate.  It is therefore an exact layout snapshot when the
    original calibration artifact is stored on another machine.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    source_format = str(payload.get("format", ""))
    if source_format == "lodiq_grca_calibration_v1":
        quant_format = str(payload.get("quant_format", ""))
        group_size = int(payload.get("group_size", -1))
        records = payload.get("channel_records")
        source_kind = "calibration_artifact"
    elif source_format in {
        "lodiq_packed_mxfp4_v1",
        "lodiq_packed_nvfp4_v1",
        "lodiq_packed_int4_v1",
    }:
        modules = payload.get("modules")
        if not isinstance(modules, dict):
            raise ValueError("packed layout source has no modules")
        records = {
            name: {
                "perm": module["perm"],
                "localized_channels": module["localized_channels"],
            }
            for name, module in modules.items()
        }
        quant_format = str(payload.get("quant_format", ""))
        group_sizes = {int(module["group_size"]) for module in modules.values()}
        if len(group_sizes) != 1:
            raise ValueError("packed layout source uses more than one group size")
        group_size = group_sizes.pop()
        source_kind = "packed_layout_snapshot"
    else:
        raise ValueError("layout source must be a LoDiQ calibration artifact or packed LoDiQ metadata")
    spec = get_quant_format_spec(quant_format)
    if group_size != spec.group_size:
        raise ValueError("layout source quant format/group size mismatch")
    if not isinstance(records, dict) or not records:
        raise ValueError("layout source has no channel records")
    localized = {int(record["localized_channels"]) for record in records.values()}
    if len(localized) != 1:
        raise ValueError("zero-step ablation requires one uniform localized-channel count")
    return records, quant_format, group_size, localized.pop(), source_kind


def _load_mask_from_packed(path: Path, eligible_names: set[str]) -> tuple[list[str], dict[str, object]]:
    packed = json.loads(path.read_text(encoding="utf-8"))
    modules = packed.get("modules")
    if not isinstance(modules, dict):
        raise ValueError("packed mask source has no modules metadata")
    unknown = set(modules) - eligible_names
    missing = eligible_names - set(modules)
    if unknown or missing:
        raise ValueError(
            "packed mask source and calibration artifact disagree on eligible modules: "
            f"unknown={sorted(unknown)[:3]}, missing={sorted(missing)[:3]}"
        )
    selected = sorted(name for name, module in modules.items() if module.get("candidate_type") == "rc")
    invalid = [name for name, module in modules.items() if module.get("candidate_type") not in {"rc", "tail_only"}]
    if invalid:
        raise ValueError(f"unsupported candidate type in mask source: {invalid[:3]}")
    return selected, {
        "format": "lodiq_residual_mask_v1",
        "source_packed_metadata": str(path.resolve()),
        "eligible_linear_names": sorted(eligible_names),
        "selected_rc_names": selected,
    }


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return _sha256_bytes(raw)


def _corrective_parameter_count(model) -> tuple[int, int, int]:
    primary = 0
    residual = 0
    residual_layers = 0
    for module in model.modules():
        if not isinstance(module, FakeQuantRCLinear):
            continue
        primary += module.primary_weight.numel()
        if module.candidate_type == "rc":
            residual += module.residual_weight.numel()
            residual_layers += 1
    return primary + residual, primary, residual_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a strictly zero-step LoDiQ initialization.")
    parser.add_argument("--model", required=True, help="Original BF16 base checkpoint.")
    layout_group = parser.add_mutually_exclusive_group(required=True)
    layout_group.add_argument("--calibration-artifact", type=Path)
    layout_group.add_argument(
        "--packed-layout-source",
        type=Path,
        help="Existing packed LoDiQ metadata containing the exact applied channel permutations.",
    )
    parser.add_argument("--mask-source", required=True, type=Path, help="Existing packed LoDiQ metadata defining the exact RC mask.")
    parser.add_argument("--mask-output", required=True, type=Path, help="Canonical mask snapshot written for the ablation record.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New packed LoDiQ checkpoint; must not exist.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Per-variant paper result directory for manifest/logs.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--expected-k", type=int, default=128)
    parser.add_argument(
        "--expected-quant-format",
        choices=("mxfp4", "nvfp4", "int4"),
        default="mxfp4",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {args.output_dir}")
    layout_path = args.calibration_artifact or args.packed_layout_source
    assert layout_path is not None
    records, quant_format, group_size, localized_channels, layout_source_kind = _load_layout_source(layout_path)
    if localized_channels != args.expected_k:
        raise ValueError(f"artifact K={localized_channels}, expected K={args.expected_k}")
    if quant_format != args.expected_quant_format:
        raise ValueError(f"layout source format={quant_format}, expected {args.expected_quant_format}")

    selected_rc_names, mask_payload = _load_mask_from_packed(args.mask_source, set(records))
    _write_json(args.mask_output, mask_payload)
    mask_sha256 = _sha256_file(args.mask_output)

    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    model = load_causal_lm(args.model, pick_dtype(args.dtype), args.trust_remote_code, device)
    embedding = model.get_input_embeddings().weight
    base_embedding_sha256 = _tensor_sha256(embedding)

    report = inject_lodiq_linears(
        model,
        records,
        group_size=group_size,
        ste=True,
        fp32_accum=True,
        quant_format=quant_format,
        candidate_type="rc",
        rc_names=selected_rc_names,
    )
    if report.replaced != len(records):
        raise RuntimeError(f"injected {report.replaced} modules, expected {len(records)}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    corrective_params, primary_params, residual_layers = _corrective_parameter_count(model)
    if residual_layers != len(selected_rc_names):
        raise RuntimeError("injected residual layer count differs from selected mask")

    prepare_model_for_hf_save(model)
    exported = export_packed_lodiq(model, tokenizer, args.output_dir)
    if exported != len(records):
        raise RuntimeError(f"exported {exported} modules, expected {len(records)}")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "lodiq_zero_step_export_v1",
        "strict_zero_step": True,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "actually_optimized_params": 0,
        "corrective_params": corrective_params,
        "primary_corrective_params": primary_params,
        "residual_layers": residual_layers,
        "eligible_layers": len(records),
        "localized_channels": localized_channels,
        "quant_format": quant_format,
        "group_size": group_size,
        "layout_source_kind": layout_source_kind,
        "layout_source": str(layout_path.resolve()),
        "layout_source_sha256": _sha256_file(layout_path),
        "mask_path": str(args.mask_output.resolve()),
        "mask_sha256": mask_sha256,
        "mask_source": str(args.mask_source.resolve()),
        "base_model": str(Path(args.model).resolve()),
        "base_embedding_tensor": "model.embed_tokens.weight",
        "base_embedding_sha256": base_embedding_sha256,
        "output_dir": str(args.output_dir.resolve()),
        "injected_layers": report.replaced,
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" and torch.cuda.is_available() else None,
        "platform": platform.platform(),
        "command": sys.argv,
    }
    _write_json(args.run_dir / "zero_step_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
