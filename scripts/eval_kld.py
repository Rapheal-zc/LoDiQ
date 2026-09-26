"""Offline top-k-plus-remainder KL check for BF16 and packed LoDiQ models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lodiq.data.calibration import load_calibration_batches
from lodiq.models.checkpoint import classify_checkpoint
from lodiq.models.runtime import load_causal_lm, load_tokenizer, model_input_device, pick_dtype


TEACHER_CACHE_FORMAT = "lodiq_teacher_topk_cache_v1"


@torch.no_grad()
def _summary(logits: torch.Tensor, topk: int, tokens: int) -> dict[str, torch.Tensor]:
    logits = logits[:, -min(tokens, logits.shape[1]) :].float()
    log_norm = torch.logsumexp(logits, dim=-1)
    top_logits, indices = logits.topk(topk, dim=-1)
    log_probs = top_logits - log_norm.unsqueeze(-1)
    return {
        "indices": indices.cpu(),
        "log_probs": log_probs.cpu(),
        "remainder": (1 - log_probs.exp().sum(-1)).clamp_min(1e-12).cpu(),
    }


@torch.no_grad()
def _kl(teacher: dict[str, torch.Tensor], student_logits: torch.Tensor) -> float:
    indices = teacher["indices"].to(student_logits.device)
    teacher_log_probs = teacher["log_probs"].to(student_logits.device)
    student_logits = student_logits[:, -indices.shape[1] :].float()
    student_log_norm = torch.logsumexp(student_logits, dim=-1)
    student_log_probs = student_logits.gather(-1, indices) - student_log_norm.unsqueeze(-1)
    student_remainder = (1 - student_log_probs.exp().sum(-1)).clamp_min(1e-12)
    teacher_remainder = teacher.get("remainder", teacher.get("tail"))
    if teacher_remainder is None:
        raise ValueError("Teacher cache is missing the vocabulary-remainder mass")
    teacher_remainder = teacher_remainder.to(student_logits.device)
    return float((teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum(-1).add(
        teacher_remainder * (teacher_remainder.log() - student_remainder.log())
    ).mean().cpu())


def _build_teacher_cache(
    base_model: str,
    calib_data: str,
    *,
    samples: int,
    seq_len: int,
    score_tokens: int,
    topk: int,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool,
) -> dict[str, object]:
    """Run the BF16 teacher alone and keep only the KL-sufficient logits summary."""
    tokenizer = load_tokenizer(base_model, trust_remote_code)
    batches = load_calibration_batches(
        tokenizer, calib_data, n_samples=samples, seq_len=seq_len, seed=0
    )
    teacher = load_causal_lm(base_model, dtype, trust_remote_code, device)
    records: list[dict[str, torch.Tensor]] = []
    try:
        for input_ids in batches:
            input_ids = input_ids.to(model_input_device(teacher, device))
            logits = teacher(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
            ).logits
            records.append({
                "input_ids": input_ids.cpu(),
                "teacher": _summary(logits, topk, score_tokens),
            })
    finally:
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "format": TEACHER_CACHE_FORMAT,
        "base_model": str(Path(base_model).resolve()),
        "calib_data": str(Path(calib_data).resolve()),
        "samples": len(records),
        "seq_len": seq_len,
        "score_tokens": score_tokens,
        "topk": topk,
        "records": records,
    }


def _load_teacher_cache(path: Path) -> dict[str, object]:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or cache.get("format") != TEACHER_CACHE_FORMAT:
        raise ValueError(f"Unsupported teacher cache format: {path}")
    records = cache.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Teacher cache has no records: {path}")
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure top-k-plus-remainder KL between two checkpoints."
    )
    parser.add_argument("--base-model")
    parser.add_argument("--test-model", required=True)
    parser.add_argument("--calib-data", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--score-tokens", type=int, default=128)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument(
        "--teacher-cache",
        type=Path,
        default=None,
        help=(
            "Optional CPU cache of teacher top-k-plus-remainder targets. If absent, build it from --base-model "
            "then release the teacher before loading the student; if present, reuse it."
        ),
    )
    parser.add_argument(
        "--refresh-teacher-cache",
        action="store_true",
        help="Rebuild --teacher-cache even when it already exists.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.refresh_teacher_cache and args.teacher_cache is None:
        parser.error("--refresh-teacher-cache requires --teacher-cache")

    cache_status = "disabled"
    if args.teacher_cache is not None and args.teacher_cache.is_file() and not args.refresh_teacher_cache:
        cache = _load_teacher_cache(args.teacher_cache)
        cache_status = "reused"
    else:
        if args.base_model is None:
            parser.error("--base-model is required when no reusable --teacher-cache is available")
        cache = _build_teacher_cache(
            args.base_model,
            args.calib_data,
            samples=args.samples,
            seq_len=args.seq_len,
            score_tokens=args.score_tokens,
            topk=args.topk,
            device=device,
            dtype=pick_dtype(args.dtype),
            trust_remote_code=args.trust_remote_code,
        )
        if args.teacher_cache is not None:
            args.teacher_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, args.teacher_cache)
            cache_status = "built"

    test = load_causal_lm(args.test_model, pick_dtype(args.dtype), args.trust_remote_code, device)
    values = []
    for record in cache["records"]:
        input_ids = record["input_ids"].to(model_input_device(test, device))
        mask = torch.ones_like(input_ids)
        student = test(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
        values.append(_kl(record["teacher"], student))
    payload = {
        "base_model": args.base_model,
        "test_model": args.test_model,
        "test_checkpoint": classify_checkpoint(args.test_model).kind,
        "prefill_kld": sum(values) / max(len(values), 1),
        "samples": len(values),
        "topk": int(cache["topk"]),
        "score_tokens": int(cache["score_tokens"]),
        "teacher_cache": str(args.teacher_cache.resolve()) if args.teacher_cache else None,
        "teacher_cache_status": cache_status,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
