"""Offline LoDiQ channel localization and GRCA scoring."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from lodiq.method import (
    build_channel_records,
    collect_activation_amax,
    collect_fisher_scores,
    collect_propagated_impact_scores,
    allocate_grca,
)
from lodiq.io import write_json
from lodiq.models.runtime import load_causal_lm, load_tokenizer, model_input_device, pick_dtype, restore_lodiq_train_mode
from lodiq.quantization import get_quant_format_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run channel localization and offline GRCA scoring.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calib-data", required=True, help="Local .pt/.jsonl/.txt token calibration data.")
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-seq-len", type=int, default=2048)
    parser.add_argument("--score-samples", type=int, default=64)
    parser.add_argument("--score-seq-len", type=int, default=512)
    parser.add_argument(
        "--score-tokens",
        type=int,
        default=None,
        help="Scored next-token positions per sequence (default: the full sequence, score-seq-len - 1).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k-channels", type=int, default=128)
    parser.add_argument("--quant-format", choices=("mxfp4", "nvfp4", "int4"), default="mxfp4")
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--include", action="append", default=None)
    parser.add_argument("--exclude", action="append", default=["lm_head"])
    parser.add_argument("--preview-budget-percent", type=float, action="append", default=None)
    return parser.parse_args()


def _serializable_records(records):
    tensor_fields = (
        "perm",
        "amax_order",
        "propagated_impact",
        "head_channels",
        "selected_channels",
    )
    return {
        name: {
            **{
                field: record[field].detach().cpu().tolist()
                for field in tensor_fields
                if field in record
            },
            "localized_channels": int(record["localized_channels"]),
        }
        for name, record in records.items()
    }


def main() -> None:
    args = parse_args()
    quant_spec = get_quant_format_spec(args.quant_format)
    if args.top_k_channels <= 0 or args.top_k_channels % quant_spec.group_size:
        raise ValueError(
            f"--top-k-channels must be a positive multiple of {quant_spec.group_size} "
            f"for {quant_spec.name}"
        )
    score_tokens = args.score_tokens if args.score_tokens is not None else args.score_seq_len - 1
    if score_tokens < 1 or score_tokens > args.score_seq_len - 1:
        raise ValueError("--score-tokens must be in [1, score-seq-len - 1]")
    device = torch.device(args.device)
    started = time.time()
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    model = load_causal_lm(args.model, pick_dtype(args.dtype), args.trust_remote_code, device)
    print(f"patched_moe_modules={restore_lodiq_train_mode(model)}")
    input_device = model_input_device(model, device)
    amax = collect_activation_amax(
        model,
        tokenizer,
        calib_set=args.calib_data,
        n_samples=args.calib_samples,
        seq_len=args.calib_seq_len,
        seed=args.seed,
        input_device=input_device,
        include=args.include,
        exclude=args.exclude,
        group_size=quant_spec.group_size,
    )
    channel_scores = collect_propagated_impact_scores(
        model,
        tokenizer,
        amax,
        calib_set=args.calib_data,
        n_samples=args.calib_samples,
        seq_len=args.calib_seq_len,
        seed=args.seed,
        input_device=input_device,
        include=args.include,
        exclude=args.exclude,
        group_size=quant_spec.group_size,
        quant_format=quant_spec.name,
    )
    records = build_channel_records(
        model,
        amax,
        channel_scores,
        localized_channels=args.top_k_channels,
        group_size=quant_spec.group_size,
    )
    scores = collect_fisher_scores(
        model,
        tokenizer,
        records,
        calib_set=args.calib_data,
        n_samples=args.score_samples,
        seq_len=args.score_seq_len,
        score_tokens=score_tokens,
        seed=args.seed,
        input_device=input_device,
        group_size=quant_spec.group_size,
        quant_format=quant_spec.name,
        confidence_z=args.confidence_z,
    )
    previews = {}
    for percent in args.preview_budget_percent or []:
        if not 0.0 <= percent <= 100.0:
            raise ValueError("--preview-budget-percent must be in [0, 100]")
        previews[str(percent)] = allocate_grca(scores, budget_ratio=percent / 100.0)
    artifact = {
        "format": "lodiq_grca_calibration_v1",
        "model": args.model,
        "quant_format": quant_spec.name,
        "group_size": quant_spec.group_size,
        "top_k_channels": args.top_k_channels,
        "channel_localization": "propagated_impact",
        "calibration": {"data": str(args.calib_data), "samples": args.calib_samples, "seq_len": args.calib_seq_len, "seed": args.seed},
        "channel_records": _serializable_records(records),
        "fisher_scores": scores,
        "preview_policies": previews,
        "elapsed_sec": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, artifact)
    print(f"calibration_artifact={args.output}")
    print(f"calibrated_linears={len(records)} full_rc_parameter_cost={scores['full_rc_parameter_cost']}")


if __name__ == "__main__":
    main()
