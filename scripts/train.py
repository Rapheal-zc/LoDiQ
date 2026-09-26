"""Unified LoDiQ training/export entry point."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from lodiq.data.cache import (
    TOPK_REMAINDER_CACHE_MODE,
    load_cache_info,
    load_cache_samples,
    validate_topk_remainder_cache_info,
)
from lodiq.method import allocate_grca, freeze_non_candidate_parameters, inject_lodiq_linears
from lodiq.export.packed import export_packed_lodiq, export_packed_rtn
from lodiq.io import write_json
from lodiq.models.runtime import (
    load_causal_lm,
    load_tokenizer,
    pick_dtype,
    prepare_model_for_hf_save,
    restore_lodiq_train_mode,
)
from lodiq.quantization import get_quant_format_spec
from lodiq.training.losses import batch_loss, evaluate, validate_full_sequence_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a LoDiQ profile, or export a BF16/RTN baseline.")
    parser.add_argument("--mode", choices=("lodiq", "rtn", "bf16"), default="lodiq")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-artifact", type=Path)
    parser.add_argument(
        "--profile",
        choices=("lite", "pro", "max"),
        default=None,
        help="Paper profile: Lite=0%%, Pro=50%% GRCA, Max=100%% residual budget.",
    )
    parser.add_argument(
        "--budget-percent",
        type=float,
        default=None,
        help="Custom residual-parameter budget. Omit to use --profile (default: Pro).",
    )
    parser.add_argument(
        "--quant-format",
        choices=("mxfp4", "nvfp4", "int4"),
        default=None,
        help="Required only for RTN; LoDiQ reads the format from its calibration artifact.",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--kl-chunk-tokens",
        type=int,
        default=64,
        help="Supervised tokens per top-k-plus-remainder KL chunk; bounds temporary full-vocabulary memory.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=0, help="Optimizer steps; 0 trains for --epochs.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use deterministic CUDA algorithms for reproducible paper runs.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Recompute activations during backward to reduce training memory.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _load_artifact(path: Path, budget_percent: float):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("format") != "lodiq_grca_calibration_v1":
        raise ValueError("Unsupported LoDiQ calibration artifact")
    quant_spec = get_quant_format_spec(str(artifact.get("quant_format", "")))
    if int(artifact.get("group_size", -1)) != quant_spec.group_size:
        raise ValueError("Calibration artifact quant_format/group_size mismatch")
    fisher_scores = artifact["fisher_scores"]
    if fisher_scores.get("quant_format") != quant_spec.name or int(fisher_scores.get("group_size", -1)) != quant_spec.group_size:
        raise ValueError("Calibration artifact GRCA protocol does not match its quant format")
    policy = allocate_grca(fisher_scores, budget_ratio=budget_percent / 100.0)
    channel_records = artifact["channel_records"]
    return channel_records, policy, quant_spec


def _write_metric(path: Path, payload: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _supervised_tokens(sample: dict[str, object]) -> int:
    cached = sample.get("supervised_tokens")
    if cached is not None:
        return int(cached)
    return int(sample["target_positions"].numel())


def main() -> None:
    args = parse_args()
    if args.profile is not None and args.budget_percent is not None:
        raise ValueError("Specify either --profile or --budget-percent, not both")
    profile_budget = {"lite": 0.0, "pro": 50.0, "max": 100.0}
    args.budget_percent = (
        profile_budget[args.profile]
        if args.profile is not None
        else (50.0 if args.budget_percent is None else args.budget_percent)
    )
    if not 0.0 <= args.budget_percent <= 100.0:
        raise ValueError("--budget-percent must be in [0, 100]")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be positive")
    if args.kl_chunk_tokens < 1:
        raise ValueError("--kl-chunk-tokens must be positive")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    started = time.time()
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    device = torch.device(args.device)
    model = load_causal_lm(args.model, pick_dtype(args.dtype), args.trust_remote_code, device)
    if args.mode == "lodiq":
        restore_lodiq_train_mode(model)
    selected_names: list[str] = []
    channel_records = None
    policy = None
    quant_spec = None

    if args.mode == "lodiq":
        if args.calibration_artifact is None:
            raise ValueError("--calibration-artifact is required for --mode lodiq")
        channel_records, policy, quant_spec = _load_artifact(args.calibration_artifact, args.budget_percent)
        if args.quant_format is not None and args.quant_format != quant_spec.name:
            raise ValueError(
                f"--quant-format={args.quant_format} conflicts with calibration format={quant_spec.name}"
            )
        selected_names = list(policy["selected_rc_names"])
        report = inject_lodiq_linears(
            model,
            channel_records,
            group_size=quant_spec.group_size,
            ste=True,
            fp32_accum=True,
            quant_format=quant_spec.name,
            candidate_type="rc",
            rc_names=selected_names,
        )
        trainable = freeze_non_candidate_parameters(model)
        if trainable <= 0:
            raise RuntimeError("No trainable LoDiQ corrective parameters were selected")
        if args.gradient_checkpointing:
            if not hasattr(model, "gradient_checkpointing_enable"):
                raise RuntimeError("Model does not support gradient checkpointing")
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "config"):
                model.config.use_cache = False
        if args.cache_dir is None:
            raise ValueError("--cache-dir is required for --mode lodiq")
        train_cache_path = args.cache_dir / "train.pt"
        train_info = load_cache_info(train_cache_path)
        validate_topk_remainder_cache_info(train_info, "train")
        train_samples = load_cache_samples(train_cache_path)
        validate_full_sequence_cache(train_samples, "train")
        val_cache_path = args.cache_dir / "val.pt"
        val_samples = []
        if val_cache_path.exists():
            val_info = load_cache_info(val_cache_path)
            validate_topk_remainder_cache_info(val_info, "val")
            if val_info["top_k"] != train_info["top_k"]:
                raise RuntimeError("train and val caches use different top_k values")
            val_samples = load_cache_samples(val_cache_path)
            validate_full_sequence_cache(val_samples, "val")
        trainable_parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        metrics_path = args.output_dir / "metrics.jsonl"
        eval_batch_size = args.eval_batch_size or args.batch_size
        if val_samples:
            initial_val_loss = evaluate(
                model,
                val_samples,
                device,
                args.eval_samples,
                eval_batch_size,
                tokenizer.pad_token_id or 0,
                args.kl_chunk_tokens,
            )
            _write_metric(
                metrics_path,
                {"event": "validation", "step": 0, "loss": initial_val_loss},
            )
        completed_steps = 0
        stop_training = False
        updates_per_epoch = math.ceil(len(train_samples) / (args.batch_size * args.gradient_accumulation_steps))
        total_epochs = args.epochs if args.steps <= 0 else math.ceil(args.steps / updates_per_epoch)
        for epoch in range(total_epochs):
            model.train()
            order = list(range(len(train_samples)))
            random.Random(args.seed + epoch).shuffle(order)
            update_size = args.batch_size * args.gradient_accumulation_steps
            for step, update_start in enumerate(range(0, len(order), update_size), start=1):
                if args.steps > 0 and completed_steps >= args.steps:
                    stop_training = True
                    break
                update_indices = order[update_start : update_start + update_size]
                micro_batches = []
                for micro_start in range(0, len(update_indices), args.batch_size):
                    indices = update_indices[micro_start : micro_start + args.batch_size]
                    batch = [train_samples[index] for index in indices]
                    tokens = sum(_supervised_tokens(sample) for sample in batch)
                    if tokens <= 0:
                        raise RuntimeError("empty distillation micro-batch")
                    micro_batches.append((batch, tokens))
                step_tokens = sum(tokens for _, tokens in micro_batches)
                optimizer.zero_grad(set_to_none=True)
                weighted_loss = 0.0
                for batch, tokens in micro_batches:
                    loss, details = batch_loss(
                        model,
                        batch,
                        device,
                        tokenizer.pad_token_id or 0,
                        args.kl_chunk_tokens,
                    )
                    if int(details["tokens"]) != tokens:
                        raise RuntimeError(f"token count mismatch: {details['tokens']} vs {tokens}")
                    loss_weight = tokens / step_tokens
                    (loss * loss_weight).backward()
                    weighted_loss += float(loss.detach().cpu()) * loss_weight
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                completed_steps += 1
                _write_metric(
                    metrics_path,
                    {
                        "event": "train",
                        "epoch": epoch,
                        "step": step,
                        "loss": weighted_loss,
                        "topk_remainder_kl_loss": weighted_loss,
                        "tokens": step_tokens,
                        "micro_batches": len(micro_batches),
                        "grad_norm_before_clip": float(grad_norm.detach().cpu()),
                    },
                )
            if stop_training:
                break
            if val_samples:
                val_loss = evaluate(
                    model,
                    val_samples,
                    device,
                    args.eval_samples,
                    eval_batch_size,
                    tokenizer.pad_token_id or 0,
                    args.kl_chunk_tokens,
                )
                _write_metric(
                    metrics_path,
                    {"event": "validation", "epoch": epoch, "step": completed_steps, "loss": val_loss},
                )
        if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        prepare_model_for_hf_save(model)
        packed_count = export_packed_lodiq(model, tokenizer, args.output_dir / "final")
    elif args.mode == "rtn":
        quant_spec = get_quant_format_spec(args.quant_format or "mxfp4")
        model.eval()
        prepare_model_for_hf_save(model)
        packed_count = export_packed_rtn(
            model,
            tokenizer,
            args.output_dir / "final",
            quant_format=quant_spec.name,
        )
    else:
        model.eval()
        prepare_model_for_hf_save(model)
        final_dir = args.output_dir / "final"
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        packed_count = 0

    summary = {
        "format": "lodiq_run_v1",
        "mode": args.mode,
        "model": args.model,
        "quant_format": quant_spec.name if quant_spec is not None else None,
        "profile": policy["profile"] if policy is not None else args.mode.upper(),
        "budget_ratio": args.budget_percent / 100.0 if args.mode == "lodiq" else None,
        "budget_percent": args.budget_percent if args.mode == "lodiq" else None,
        "selected_rc_count": len(selected_names),
        "selected_rc_names": selected_names,
        "localized_linears": report.replaced if args.mode == "lodiq" else 0,
        "packed_linears": packed_count,
        "deterministic": args.deterministic,
        "gradient_checkpointing": args.gradient_checkpointing,
        "seed": args.seed,
        "epochs": args.epochs,
        "steps": completed_steps if args.mode == "lodiq" else 0,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "cache_mode": TOPK_REMAINDER_CACHE_MODE if args.mode == "lodiq" else None,
        "cache_format": train_info.get("cache_format") if args.mode == "lodiq" else None,
        "top_k": train_info.get("top_k") if args.mode == "lodiq" else None,
        "kl_chunk_tokens": args.kl_chunk_tokens if args.mode == "lodiq" else None,
        "elapsed_sec": time.time() - started,
    }
    write_json(args.output_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
