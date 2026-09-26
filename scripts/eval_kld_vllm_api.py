"""Evaluate compact top-k-plus-remainder KL through a running vLLM server.

The public vLLM API cannot ask for arbitrary token ids at a prompt position.
It does, however, always return the log probability of each *prompt token*.
For every teacher top-k target, this script appends that target to the same
prefix and reads its final prompt log probability.  This is exact for the
compact KL used by LoDiQ, while keeping the vLLM plugin and inference path
unchanged.

This is a diagnostic utility, not a throughput benchmark.  It intentionally
defaults to a small workload because each scored position requires top-k
prefix queries.  Use --teacher-cache to reuse the BF16 side across students.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib import request

import torch

from lodiq.data.calibration import load_calibration_batches
from lodiq.models.runtime import (load_causal_lm, load_tokenizer,
                                  model_input_device, pick_dtype)


CACHE_FORMAT = "lodiq_vllm_kld_teacher_topk_remainder_v1"
LEGACY_CACHE_FORMAT = "lodiq_vllm_kld_teacher_topk_v1"


def _summary(logits: torch.Tensor, topk: int, score_tokens: int) -> dict[str, torch.Tensor]:
    logits = logits[:, -min(score_tokens, logits.shape[1]):].float()
    log_norm = torch.logsumexp(logits, dim=-1)
    top_logits, indices = logits.topk(topk, dim=-1)
    log_probs = top_logits - log_norm.unsqueeze(-1)
    remainder = (1 - log_probs.exp().sum(dim=-1)).clamp_min(1e-12)
    return {
        "indices": indices.cpu().to(torch.int32),
        "log_probs": log_probs.cpu().to(torch.float32),
        "remainder": remainder.cpu().to(torch.float32),
    }


@torch.no_grad()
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
) -> dict[str, Any]:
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
        "format": CACHE_FORMAT,
        "base_model": str(Path(base_model).resolve()),
        "calib_data": str(Path(calib_data).resolve()),
        "samples": len(records),
        "seq_len": seq_len,
        "score_tokens": score_tokens,
        "topk": topk,
        "records": records,
    }


def _load_cache(path: Path) -> dict[str, Any]:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or cache.get("format") not in {CACHE_FORMAT, LEGACY_CACHE_FORMAT}:
        raise ValueError(f"Unsupported vLLM KL teacher cache: {path}")
    if not cache.get("records"):
        raise ValueError(f"Teacher cache has no records: {path}")
    return cache


def _completion_logprobs(
    base_url: str,
    model: str,
    prompts: list[list[int]],
    timeout: float,
) -> list[float]:
    """Return p(final prompt token | preceding prompt tokens) for each prompt."""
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
    result: list[float] = []
    for index, prompt in enumerate(prompts):
        prompt_logprobs = choices[index].get("prompt_logprobs")
        if not prompt_logprobs or not prompt_logprobs[-1]:
            raise RuntimeError("vLLM response did not contain final prompt logprobs")
        entry = prompt_logprobs[-1].get(str(prompt[-1]))
        if entry is None:
            raise RuntimeError("vLLM omitted the requested final prompt token logprob")
        result.append(float(entry["logprob"]))
    return result


def _student_logprobs(
    cache: dict[str, Any],
    *,
    base_url: str,
    model: str,
    query_batch_size: int,
    timeout: float,
) -> list[torch.Tensor]:
    all_student_logprobs: list[torch.Tensor] = []
    for record in cache["records"]:
        input_ids = record["input_ids"].reshape(-1).tolist()
        teacher = record["teacher"]
        indices = teacher["indices"].to(torch.long)
        if indices.ndim == 3:
            if indices.shape[0] != 1:
                raise ValueError("vLLM compact KL currently requires one sequence per cache record")
            indices = indices[0]
        score_tokens, topk = indices.shape
        start = len(input_ids) - score_tokens
        queries: list[list[int]] = []
        query_meta: list[tuple[int, int]] = []
        for local_pos in range(score_tokens):
            # Teacher logit at position t predicts the token appended after x[:t+1].
            prefix = input_ids[:start + local_pos + 1]
            for rank, token_id in enumerate(indices[local_pos].tolist()):
                queries.append(prefix + [int(token_id)])
                query_meta.append((local_pos, rank))
        values = torch.empty((score_tokens, topk), dtype=torch.float32)
        for begin in range(0, len(queries), query_batch_size):
            batch = queries[begin:begin + query_batch_size]
            logprobs = _completion_logprobs(base_url, model, batch, timeout)
            for offset, logprob in enumerate(logprobs):
                pos, rank = query_meta[begin + offset]
                values[pos, rank] = logprob
        all_student_logprobs.append(values)
    return all_student_logprobs


def _compact_kl(teacher: dict[str, torch.Tensor], student_logprobs: torch.Tensor) -> torch.Tensor:
    teacher_logprobs = teacher["log_probs"].float()
    teacher_remainder = teacher.get("remainder", teacher.get("tail"))
    if teacher_remainder is None:
        raise ValueError("Teacher cache is missing the vocabulary-remainder mass")
    teacher_remainder = teacher_remainder.float()
    if teacher_logprobs.ndim == 3:
        if teacher_logprobs.shape[0] != 1:
            raise ValueError("vLLM compact KL currently requires one sequence per cache record")
        teacher_logprobs = teacher_logprobs[0]
        teacher_remainder = teacher_remainder[0]
    student_remainder = (1 - student_logprobs.exp().sum(dim=-1)).clamp_min(1e-12)
    topk_term = (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs)).sum(dim=-1)
    remainder_term = teacher_remainder * (teacher_remainder.log() - student_remainder.log())
    return topk_term + remainder_term


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LoDiQ compact KL through a running vLLM server.")
    parser.add_argument("--base-model", help="BF16 teacher path; required when building a cache.")
    parser.add_argument("--calib-data", help="Calibration text file; required when building a cache.")
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--refresh-teacher-cache", action="store_true")
    parser.add_argument("--vllm-base-url", required=True)
    parser.add_argument("--vllm-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--score-tokens", type=int, default=8)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.query_batch_size < 1:
        parser.error("--query-batch-size must be positive")
    if args.refresh_teacher_cache or not args.teacher_cache.is_file():
        if not args.base_model or not args.calib_data:
            parser.error("--base-model and --calib-data are required when building the teacher cache")
        cache = _build_teacher_cache(
            args.base_model,
            args.calib_data,
            samples=args.samples,
            seq_len=args.seq_len,
            score_tokens=args.score_tokens,
            topk=args.topk,
            device=torch.device(args.device),
            dtype=pick_dtype(args.dtype),
            trust_remote_code=args.trust_remote_code,
        )
        args.teacher_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, args.teacher_cache)
        cache_status = "built"
    else:
        cache = _load_cache(args.teacher_cache)
        cache_status = "reused"

    student_records = _student_logprobs(
        cache,
        base_url=args.vllm_base_url,
        model=args.vllm_model,
        query_batch_size=args.query_batch_size,
        timeout=args.timeout,
    )
    per_record = [_compact_kl(record["teacher"], student) for record, student in zip(cache["records"], student_records)]
    per_token = torch.cat(per_record)
    payload = {
        "vllm_base_url": args.vllm_base_url,
        "vllm_model": args.vllm_model,
        "compact_kld": float(per_token.mean()),
        "samples": len(per_record),
        "scored_tokens": int(per_token.numel()),
        "topk": int(cache["topk"]),
        "teacher_cache": str(args.teacher_cache.resolve()),
        "teacher_cache_status": cache_status,
        "query_count": int(per_token.numel() * int(cache["topk"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
