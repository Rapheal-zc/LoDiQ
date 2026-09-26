"""Evaluate CrossingBits-style prefill/decode top-k-plus-remainder KL natively.

The reference cache contains teacher top-16 conditional distributions and their
true coverage mass.  This evaluator uses exactly those cached samples and
teacher-forced decode tokens, so it is directly comparable to the historic
``run_kld_eval.py`` protocol while loading a current packed LoDiQ checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lodiq.models.checkpoint import classify_checkpoint
from lodiq.models.runtime import load_causal_lm, model_input_device, pick_dtype


EPS = 1e-12


def _compact_kl(
    teacher_indices: torch.Tensor,
    teacher_probs: torch.Tensor,
    teacher_mass: torch.Tensor,
    student_logits: torch.Tensor,
) -> tuple[float, int, int]:
    """Return sum KL, top-1 disagreements, and token count for one segment."""
    indices = teacher_indices.to(student_logits.device, dtype=torch.long)
    probs = teacher_probs.to(student_logits.device, dtype=torch.float64)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    mass = teacher_mass.to(student_logits.device, dtype=torch.float64).clamp(EPS, 1.0)
    logits = student_logits.to(torch.float64)
    log_norm = torch.logsumexp(logits, dim=-1)
    selected = logits.gather(-1, indices)
    student_log_probs = selected - log_norm.unsqueeze(-1)
    student_mass = student_log_probs.exp().sum(dim=-1).clamp(EPS, 1.0 - EPS)
    student_probs = (student_log_probs - student_log_probs.logsumexp(dim=-1, keepdim=True)).exp().clamp_min(EPS)
    kl = mass * (probs * (probs.log() - student_probs.log())).sum(dim=-1)
    kl += mass * (mass / student_mass).log()
    teacher_remainder = 1.0 - mass
    student_remainder = 1.0 - student_mass
    kl += torch.where(
        teacher_remainder > 0,
        teacher_remainder
        * (teacher_remainder.clamp_min(EPS).log() - student_remainder.clamp_min(EPS).log()),
        torch.zeros_like(teacher_remainder),
    )
    rejection = logits.argmax(dim=-1).ne(indices[:, 0]).sum()
    return float(kl.sum().cpu()), int(rejection.cpu()), int(kl.numel())


@torch.inference_mode()
def _score_sample(model: torch.nn.Module, device: torch.device, sample: dict[str, torch.Tensor]) -> dict[str, float | int]:
    prefill = sample["prefill_tokens"].reshape(-1).to(device)
    decode = sample["decode_tokens"].reshape(-1).to(device)
    ids = torch.cat((prefill, decode), dim=0).unsqueeze(0)
    input_device = model_input_device(model, device)
    ids = ids.to(input_device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
    prompt_length = prefill.numel()
    prefill_kl, prefill_rejections, prefill_length = _compact_kl(
        sample["prefill_topk_indices"],
        sample["prefill_topk_probs"],
        sample["prefill_topk_mass"],
        logits[:prompt_length],
    )
    # The reference cache intentionally excludes the initial prompt->y0 logit.
    decode_kl, decode_rejections, decode_length = _compact_kl(
        sample["decode_topk_indices"],
        sample["decode_topk_probs"],
        sample["decode_topk_mass"],
        logits[prompt_length : prompt_length + decode.numel()],
    )
    return {
        "prefill_kld_sum": prefill_kl,
        "prefill_rejections": prefill_rejections,
        "prefill_length": prefill_length,
        "decode_kld_sum": decode_kl,
        "decode_rejections": decode_rejections,
        "decode_length": decode_length,
    }


def _build_output(args: argparse.Namespace, cache: dict[str, object], rows: list[dict[str, float | int]]) -> dict[str, object]:
    totals = {
        "prefill_kld_sum": 0.0,
        "prefill_rejections": 0,
        "prefill_length": 0,
        "decode_kld_sum": 0.0,
        "decode_rejections": 0,
        "decode_length": 0,
    }
    for row in rows:
        for key in totals:
            totals[key] += row[key]
    return {
        "protocol": "crossingbits_topk_remainder_e2e_native_v1",
        "reference_info": cache.get("info", {}),
        "reference_samples": str(args.reference_samples.resolve()),
        "test_model": str(args.test_model.resolve()),
        "test_checkpoint": classify_checkpoint(args.test_model).kind,
        "samples": len(rows),
        "prefill_kld": totals["prefill_kld_sum"] / totals["prefill_length"],
        "prefill_rejection_rate": totals["prefill_rejections"] / totals["prefill_length"],
        "decode_kld": totals["decode_kld_sum"] / totals["decode_length"],
        "decode_rejection_rate": totals["decode_rejections"] / totals["decode_length"],
        "prefill_length": totals["prefill_length"],
        "decode_length": totals["decode_length"],
        "per_sample": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-model", type=Path, required=True)
    parser.add_argument("--reference-samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    cache = torch.load(args.reference_samples, map_location="cpu", weights_only=False)
    records = cache.get("samples", [])[: args.samples]
    if not records:
        raise ValueError("reference cache contains no samples")
    if args.samples < 1:
        parser.error("--samples must be positive")

    device = torch.device(args.device)
    model = load_causal_lm(args.test_model, pick_dtype(args.dtype), args.trust_remote_code, device)
    rows: list[dict[str, float | int]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    try:
        for index, sample in enumerate(records):
            row = _score_sample(model, device, sample)
            row["sample_index"] = index
            rows.append(row)
            partial.write_text(json.dumps(_build_output(args, cache, rows), indent=2), encoding="utf-8")
            print(f"[{index + 1}/{len(records)}] prefill={row['prefill_kld_sum'] / row['prefill_length']:.6f} decode={row['decode_kld_sum'] / row['decode_length']:.6f}", flush=True)
    finally:
        del model
    result = _build_output(args, cache, rows)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
