"""Run the CrossingBits-style prefill/decode compact KL through vLLM.

The input is a ``*_ref_samples.pkl`` cache produced by CrossingBits.  It holds
the BF16 teacher's top-k distribution and coverage mass over MMLU prompts and
teacher-forced decode tokens.  vLLM's public API exposes the log probability
of a prompt's final token, so each teacher top-k id is appended to the matching
prefix and queried without modifying the LoDiQ plugin or vLLM source.

This is deliberately a correctness diagnostic.  Its prefix-query construction
is much more expensive than the native evaluator and should be run on a small
number of cached samples before any large-scale use.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from urllib import request

import torch


EPS = 1e-12


def _query_final_prompt_tokens(
    base_url: str,
    model: str,
    prompts: list[list[int]],
    timeout: float,
) -> list[tuple[float, int]]:
    """Return final-token logprob and rank for every token-id prompt."""
    payload = {
        "model": model,
        "prompt": prompts,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 1,
    }
    req = request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        body = json.load(response)
    choices = {int(choice["index"]): choice for choice in body["choices"]}
    values: list[tuple[float, int]] = []
    for index, prompt in enumerate(prompts):
        prompt_logprobs = choices[index].get("prompt_logprobs")
        if not prompt_logprobs or not prompt_logprobs[-1]:
            raise RuntimeError("vLLM response omitted final prompt logprobs")
        item = prompt_logprobs[-1].get(str(prompt[-1]))
        if item is None:
            raise RuntimeError("vLLM response omitted the requested token id")
        values.append((float(item["logprob"]), int(item["rank"])))
    return values


def _score_segment(
    *,
    base_prefix: list[int],
    continuation: list[int],
    teacher_indices: torch.Tensor,
    teacher_probs: torch.Tensor,
    teacher_mass: torch.Tensor,
    base_url: str,
    model: str,
    query_batch_size: int,
    timeout: float,
) -> tuple[float, int, int]:
    """Score top-k-plus-remainder KL after each continuation token."""
    indices = teacher_indices.to(torch.long).cpu()
    probs = teacher_probs.float().cpu()
    mass = teacher_mass.float().cpu()
    if indices.ndim != 2 or indices.shape != probs.shape:
        raise ValueError("teacher top-k cache has inconsistent shapes")
    if indices.shape[0] != len(continuation):
        raise ValueError("teacher token count does not match continuation length")
    positions, topk = indices.shape
    queries: list[list[int]] = []
    meta: list[tuple[int, int]] = []
    for pos in range(positions):
        prefix = base_prefix + continuation[:pos + 1]
        for rank, token_id in enumerate(indices[pos].tolist()):
            queries.append(prefix + [int(token_id)])
            meta.append((pos, rank))
    student_logprobs = torch.empty((positions, topk), dtype=torch.float64)
    first_ranks = torch.empty(positions, dtype=torch.int64)
    for begin in range(0, len(queries), query_batch_size):
        values = _query_final_prompt_tokens(
            base_url, model, queries[begin:begin + query_batch_size], timeout
        )
        for offset, (logprob, rank_value) in enumerate(values):
            pos, rank = meta[begin + offset]
            student_logprobs[pos, rank] = logprob
            if rank == 0:
                first_ranks[pos] = rank_value

    teacher_probs = probs.to(torch.float64).clamp_min(EPS)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
    teacher_mass = mass.to(torch.float64).clamp(EPS, 1.0)
    student_mass = student_logprobs.exp().sum(dim=-1).clamp(EPS, 1.0 - EPS)
    student_probs = (student_logprobs - student_logprobs.logsumexp(dim=-1, keepdim=True)).exp().clamp_min(EPS)
    kl_topk = (teacher_probs * (teacher_probs.log() - student_probs.log())).sum(dim=-1)
    kl = teacher_mass * kl_topk + teacher_mass * (teacher_mass / student_mass).log()
    teacher_remainder = 1.0 - teacher_mass
    student_remainder = 1.0 - student_mass
    kl += torch.where(
        teacher_remainder > 0,
        teacher_remainder
        * (teacher_remainder.clamp_min(EPS).log() - student_remainder.clamp_min(EPS).log()),
        torch.zeros_like(teacher_remainder),
    )
    return float(kl.sum()), int((first_ranks != 1).sum()), positions


def _score_sample(
    sample: dict[str, torch.Tensor], **kwargs) -> dict[str, float | int]:
    prefill = sample["prefill_tokens"].reshape(-1).tolist()
    decode = sample["decode_tokens"].reshape(-1).tolist()
    # Prefill logits at position t are conditioned on prefill_tokens[:t+1].
    prefill_kl, prefill_rej, prefill_len = _score_segment(
        base_prefix=[],
        continuation=prefill,
        teacher_indices=sample["prefill_topk_indices"],
        teacher_probs=sample["prefill_topk_probs"],
        teacher_mass=sample["prefill_topk_mass"],
        **kwargs,
    )
    # Decode reference logits skip the initial generation logit, and are
    # conditioned on prompt plus the corresponding teacher-forced decode token.
    decode_kl, decode_rej, decode_len = _score_segment(
        base_prefix=prefill,
        continuation=decode,
        teacher_indices=sample["decode_topk_indices"],
        teacher_probs=sample["decode_topk_probs"],
        teacher_mass=sample["decode_topk_mass"],
        **kwargs,
    )
    return {
        "prefill_kld_sum": prefill_kl,
        "prefill_rejections": prefill_rej,
        "prefill_length": prefill_len,
        "decode_kld_sum": decode_kl,
        "decode_rejections": decode_rej,
        "decode_length": decode_len,
    }


def _build_output(args: argparse.Namespace, info: dict[str, object], per_sample: list[dict[str, float | int]]) -> dict[str, object]:
    totals = {
        "prefill_kld_sum": 0.0,
        "prefill_rejections": 0,
        "prefill_length": 0,
        "decode_kld_sum": 0.0,
        "decode_rejections": 0,
        "decode_length": 0,
    }
    for row in per_sample:
        for key in totals:
            totals[key] += row[key]
    return {
        "protocol": "crossingbits_topk_remainder_e2e_vllm_api_v1",
        "reference_info": info,
        "reference_samples": str(args.reference_samples.resolve()),
        "vllm_base_url": args.vllm_base_url,
        "vllm_model": args.vllm_model,
        "samples": len(per_sample),
        "prefill_kld": totals["prefill_kld_sum"] / totals["prefill_length"],
        "prefill_rejection_rate": totals["prefill_rejections"] / totals["prefill_length"],
        "decode_kld": totals["decode_kld_sum"] / totals["decode_length"],
        "decode_rejection_rate": totals["decode_rejections"] / totals["decode_length"],
        "prefill_length": totals["prefill_length"],
        "decode_length": totals["decode_length"],
        "query_count": sum((row["prefill_length"] + row["decode_length"]) * int(info["topk"]) for row in per_sample),
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-samples", type=Path, required=True)
    parser.add_argument("--vllm-base-url", required=True)
    parser.add_argument("--vllm-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <output>.partial, which is checkpointed after every sample.",
    )
    args = parser.parse_args()
    if args.samples < 1 or args.query_batch_size < 1:
        parser.error("--samples and --query-batch-size must be positive")
    payload = torch.load(args.reference_samples, map_location="cpu", weights_only=False)
    info = payload.get("info", {})
    records = payload.get("samples", [])[:args.samples]
    if not records:
        raise ValueError("reference cache contains no samples")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    per_sample: list[dict[str, float | int]] = []
    if args.resume and partial.is_file():
        previous = json.loads(partial.read_text(encoding="utf-8"))
        per_sample = previous.get("per_sample", [])
        if any(int(row["sample_index"]) != index for index, row in enumerate(per_sample)):
            raise ValueError(f"Invalid non-contiguous partial result: {partial}")
    if len(per_sample) > len(records):
        raise ValueError("Partial result contains more records than requested")
    for sample_index, sample in enumerate(records[len(per_sample) :], start=len(per_sample)):
        result = _score_sample(
            sample,
            base_url=args.vllm_base_url,
            model=args.vllm_model,
            query_batch_size=args.query_batch_size,
            timeout=args.timeout,
        )
        result["sample_index"] = sample_index
        per_sample.append(result)
        partial.write_text(json.dumps(_build_output(args, info, per_sample), indent=2), encoding="utf-8")
        print(f"[{sample_index + 1}/{len(records)}] complete", flush=True)
    output = _build_output(args, info, per_sample)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
