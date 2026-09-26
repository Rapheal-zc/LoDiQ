from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import torch
from tqdm import tqdm

from lodiq.data.cache import (
    TOPK_REMAINDER_CACHE_FORMAT,
    TOPK_REMAINDER_CACHE_KIND,
    TOPK_REMAINDER_CACHE_MODE,
    save_cache_split,
)
from lodiq.data.moonlight_format import tokenize_chat_pair as tokenize_moonlight_chat_pair
from lodiq.data.llama_format import tokenize_completion_pair, tokenize_instruct_chat_pair
from lodiq.data.qwen_format import format_chat_answer, format_chat_prompt
from lodiq.io import iter_jsonl, write_json
from lodiq.models.runtime import load_causal_lm, load_tokenizer, model_input_device, pick_dtype
from lodiq.training.compact_kl import build_topk_remainder_targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a full-sequence top-k-plus-remainder teacher cache for LoDiQ."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("LODIQ_MODEL"),
        help="BF16 teacher model path.",
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("cache/teacher"))
    parser.add_argument("--train-tokens", type=int, default=None, help="Target train supervised tokens.")
    parser.add_argument("--val-tokens", type=int, default=None, help="Target validation supervised tokens.")
    parser.add_argument("--train-answer-tokens", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--val-answer-tokens", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-total-len", type=int, default=1024)
    parser.add_argument(
        "--chat-format",
        choices=("qwen", "moonlight", "llama_base", "llama_instruct"),
        default="qwen",
        help="Formatting used to tokenize prompt/answer records; llama_base is a plain completion.",
    )
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument(
        "--cache-mode",
        choices=(TOPK_REMAINDER_CACHE_MODE,),
        default=TOPK_REMAINDER_CACHE_MODE,
        help="Cache top-k token log probabilities plus the vocabulary-remainder mass.",
    )
    parser.add_argument(
        "--kl-chunk-tokens",
        type=int,
        default=64,
        help="Tokens per top-k-plus-remainder construction chunk; bounds temporary full-vocabulary memory.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-mode", choices=("contiguous", "random"), default="contiguous")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional HF device_map for large models, e.g. auto. Keeps single-device behavior by default.",
    )
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--limit-records", type=int, default=0, help="Optional input record limit for smoke tests.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def tokenize_record(
    tokenizer,
    record: dict[str, object],
    max_total_len: int,
    chat_format: str = "qwen",
) -> dict[str, object] | None:
    prompt = str(record.get("prompt", "")).strip()
    answer = str(record.get("answer", "")).strip()
    if not prompt or not answer:
        return None
    if chat_format == "moonlight":
        prompt_ids, answer_ids = tokenize_moonlight_chat_pair(tokenizer, prompt, answer)
    elif chat_format == "llama_base":
        prompt_ids, answer_ids = tokenize_completion_pair(tokenizer, prompt, answer)
    elif chat_format == "llama_instruct":
        prompt_ids, answer_ids = tokenize_instruct_chat_pair(tokenizer, prompt, answer)
    else:
        prompt_ids = tokenizer(format_chat_prompt(prompt), add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(format_chat_answer(answer), add_special_tokens=False)["input_ids"]
    if not prompt_ids or not answer_ids:
        return None
    total_len = len(prompt_ids) + len(answer_ids)
    if total_len > max_total_len:
        return None
    input_ids = torch.tensor(prompt_ids + answer_ids, dtype=torch.long).unsqueeze(0)
    target_positions = torch.arange(0, total_len - 1, dtype=torch.long)
    supervised_tokens = max(total_len - 1, 0)
    if target_positions.numel() != supervised_tokens:
        raise RuntimeError("target position construction mismatch")
    return {
        "id": str(record.get("id", "")),
        "source_index": int(record.get("source_index", -1)),
        "category": str(record.get("category", "")),
        "source": str(record.get("source", "")),
        "input_ids": input_ids,
        "target_positions": target_positions,
        "prompt_tokens": len(prompt_ids),
        "answer_tokens": len(answer_ids),
        "supervised_tokens": supervised_tokens,
        "total_tokens": total_len,
    }


def collect_samples(
    tokenizer,
    input_jsonl: Path,
    max_total_len: int,
    target_tokens: int,
    limit_records: int,
    chat_format: str = "qwen",
) -> tuple[list[dict[str, object]], dict[str, int]]:
    samples: list[dict[str, object]] = []
    supervised_tokens = 0
    stats = {"seen": 0, "accepted": 0, "skipped": 0}
    with tqdm(total=target_tokens, desc="collect", unit="token", dynamic_ncols=True) as progress:
        for record in iter_jsonl(input_jsonl, limit_records):
            stats["seen"] += 1
            sample = tokenize_record(tokenizer, record, max_total_len, chat_format)
            if sample is None:
                stats["skipped"] += 1
                continue
            samples.append(sample)
            stats["accepted"] += 1
            sample_tokens = int(sample["supervised_tokens"])
            supervised_tokens += sample_tokens
            progress.update(min(sample_tokens, max(target_tokens - progress.n, 0)))
            progress.set_postfix(seen=stats["seen"], accepted=stats["accepted"])
            if supervised_tokens >= target_tokens:
                break
    if supervised_tokens < target_tokens:
        raise RuntimeError(f"Only collected {supervised_tokens} supervised tokens, need {target_tokens}.")
    stats["supervised_tokens"] = supervised_tokens
    return samples, stats


@torch.no_grad()
def attach_teacher_topk(
    model,
    samples: list[dict[str, object]],
    top_k: int,
    device: torch.device,
    split: str,
    chunk_tokens: int,
) -> list[dict[str, object]]:
    cached: list[dict[str, object]] = []
    for index, sample in enumerate(tqdm(samples, desc=f"teacher-{split}")):
        input_ids_cpu = sample["input_ids"]
        target_positions_cpu = sample["target_positions"]
        input_ids = input_ids_cpu.to(model_input_device(model, device))
        target_positions = target_positions_cpu.to(input_ids.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[0]
        target_positions = target_positions.to(logits.device, non_blocking=True)
        target_logits = logits.index_select(0, target_positions)
        indices_chunks: list[torch.Tensor] = []
        log_prob_chunks: list[torch.Tensor] = []
        for start in range(0, target_logits.shape[0], chunk_tokens):
            indices, log_probs = build_topk_remainder_targets(
                target_logits[start : start + chunk_tokens],
                top_k,
            )
            indices_chunks.append(indices)
            log_prob_chunks.append(log_probs)
        topk_indices = torch.cat(indices_chunks, dim=0)
        topk_remainder_log_probs = torch.cat(log_prob_chunks, dim=0)
        cached.append(
            {
                **sample,
                "id": sample["id"] or f"{split}_{index:08d}",
                "topk_indices": topk_indices.cpu().to(torch.int32),
                "topk_remainder_log_probs": topk_remainder_log_probs.cpu().to(torch.float16),
            }
        )
    return cached


def save_split(path: Path, info: dict[str, object], samples: list[dict[str, object]], force: bool) -> None:
    save_cache_split(path, info, samples, force)
    supervised_tokens = sum(int(s["supervised_tokens"]) for s in samples)
    answer_tokens = sum(int(s["answer_tokens"]) for s in samples)
    print(f"saved {path} samples={len(samples)} supervised_tokens={supervised_tokens} answer_tokens={answer_tokens}")


def resolve_token_target(name: str, value: int | None, legacy_value: int | None, default: int) -> int:
    if value is not None and legacy_value is not None and value != legacy_value:
        raise ValueError(f"Conflicting --{name}-tokens and deprecated --{name}-answer-tokens values.")
    target = value if value is not None else legacy_value
    return default if target is None else target


def main() -> None:
    args = parse_args()
    if not args.model:
        raise ValueError("Set LODIQ_MODEL or pass --model")
    start_time = time.time()
    if args.max_total_len < 2:
        raise ValueError("--max-total-len must be at least 2")
    if args.kl_chunk_tokens < 1:
        raise ValueError("--kl-chunk-tokens must be positive")
    train_target = resolve_token_target("train", args.train_tokens, args.train_answer_tokens, 1_000_000)
    val_target = resolve_token_target("val", args.val_tokens, args.val_answer_tokens, 100_000)
    if train_target < 1 or val_target < 1:
        raise ValueError("token targets must be positive")
    device = torch.device(args.device)
    dtype = pick_dtype(args.dtype)

    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    # Collect one sequence-length worth of slack because the train split can
    # overshoot its target by the final variable-length sample.
    samples, collect_stats = collect_samples(
        tokenizer,
        args.input_jsonl,
        args.max_total_len,
        train_target + val_target + args.max_total_len,
        args.limit_records,
        args.chat_format,
    )
    if args.split_mode == "random":
        random.Random(args.seed).shuffle(samples)

    train_samples: list[dict[str, object]] = []
    val_samples: list[dict[str, object]] = []
    train_tokens = 0
    val_tokens = 0
    for sample in samples:
        if train_tokens < train_target:
            train_samples.append(sample)
            train_tokens += int(sample["supervised_tokens"])
        else:
            val_samples.append(sample)
            val_tokens += int(sample["supervised_tokens"])
        if train_tokens >= train_target and val_tokens >= val_target:
            break
    if train_tokens < train_target or val_tokens < val_target:
        raise RuntimeError(f"Insufficient split tokens: train={train_tokens}, val={val_tokens}")

    model = load_causal_lm(args.model, dtype, args.trust_remote_code, device, device_map=args.device_map)
    model.eval()
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_cached = attach_teacher_topk(model, train_samples, args.top_k, device, "train", args.kl_chunk_tokens)
    val_cached = attach_teacher_topk(model, val_samples, args.top_k, device, "val", args.kl_chunk_tokens)

    common_info = {
        "cache_kind": TOPK_REMAINDER_CACHE_KIND,
        "cache_format": TOPK_REMAINDER_CACHE_FORMAT,
        "model": args.model,
        "input_jsonl": str(args.input_jsonl),
        "max_total_len": args.max_total_len,
        "chat_format": args.chat_format,
        "loss_scope": "full_sequence",
        "cache_mode": args.cache_mode,
        "top_k": args.top_k,
        "kl_chunk_tokens": args.kl_chunk_tokens,
        "split_mode": args.split_mode,
        "seed": args.seed,
        "dtype": args.dtype,
        "device": str(device),
        "device_map": args.device_map,
    }
    train_info = dict(common_info, split="train", requested_supervised_tokens=train_target)
    val_info = dict(common_info, split="val", requested_supervised_tokens=val_target)
    save_split(args.output_dir / "train.pt", train_info, train_cached, args.force)
    save_split(args.output_dir / "val.pt", val_info, val_cached, args.force)

    wall_time_sec = time.time() - start_time
    cuda_peak_allocated_mb = None
    cuda_peak_reserved_mb = None
    if torch.cuda.is_available() and device.type == "cuda":
        cuda_peak_allocated_mb = torch.cuda.max_memory_allocated(device) / 1024**2
        cuda_peak_reserved_mb = torch.cuda.max_memory_reserved(device) / 1024**2
    metadata = {
        **common_info,
        "train_samples": len(train_cached),
        "val_samples": len(val_cached),
        "train_supervised_tokens": sum(int(s["supervised_tokens"]) for s in train_cached),
        "val_supervised_tokens": sum(int(s["supervised_tokens"]) for s in val_cached),
        "train_answer_tokens": sum(int(s["answer_tokens"]) for s in train_cached),
        "val_answer_tokens": sum(int(s["answer_tokens"]) for s in val_cached),
        "train_total_tokens": sum(int(s["total_tokens"]) for s in train_cached),
        "val_total_tokens": sum(int(s["total_tokens"]) for s in val_cached),
        "collect_stats": collect_stats,
        "train_file": "train.pt",
        "val_file": "val.pt",
        "wall_time_sec": wall_time_sec,
        "supervised_tokens_per_sec": (train_tokens + val_tokens) / max(wall_time_sec, 1e-9),
        "cuda_peak_allocated_mb": cuda_peak_allocated_mb,
        "cuda_peak_reserved_mb": cuda_peak_reserved_mb,
    }
    meta_path = args.output_dir / "metadata.json"
    if meta_path.exists() and not args.force:
        raise FileExistsError(f"{meta_path} exists. Pass --force to overwrite.")
    write_json(meta_path, metadata)
    print(f"metadata={meta_path}")


if __name__ == "__main__":
    main()
