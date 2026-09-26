"""Normalize local prompt/answer data and write token-length-filtered JSONL.

The command accepts Arrow or Parquet records, optionally removes ``<think>``
spans, applies the selected model-family template, and skips empty or overlong
examples instead of truncating them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from lodiq.data.moonlight_format import tokenize_chat_pair as tokenize_moonlight_chat_pair
from lodiq.data.llama_format import tokenize_completion_pair, tokenize_instruct_chat_pair
from lodiq.data.qwen_format import format_chat_answer, format_chat_prompt
from lodiq.io import count_arrow_records, iter_arrow_records, normalize_text
from lodiq.models.runtime import load_tokenizer


THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare prompt/answer JSONL calibration data for LoDiQ.")
    model_default = os.environ.get("LODIQ_MODEL")
    parser.add_argument("--input", dest="inputs", action="append", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default=model_default,
        required=model_default is None,
        help="Tokenizer path used for length filtering.",
    )
    parser.add_argument(
        "--max-total-len",
        type=int,
        default=1024,
        help="Maximum formatted prompt+answer length; overlong records are skipped, not truncated.",
    )
    parser.add_argument(
        "--chat-format",
        choices=("qwen", "moonlight", "llama_base", "llama_instruct"),
        default="qwen",
        help="Formatting used for token length filtering; llama_base is a plain completion without chat markup.",
    )
    parser.add_argument(
        "--answer-mode",
        choices=("strip_think", "full"),
        default="strip_think",
        help="Use output with <think> removed, or keep the full output including reasoning.",
    )
    parser.add_argument("--max-records", type=int, default=0, help="Stop after writing this many records.")
    parser.add_argument("--category", action="append", default=None)
    parser.add_argument("--source", action="append", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def strip_think(text: object) -> str:
    value = normalize_text(text)
    value = THINK_RE.sub("", value)
    value = re.sub(r"<think>.*$", "", value, flags=re.IGNORECASE | re.DOTALL)
    value = re.sub(r"^\s*(?:Final Answer|Answer)\s*[:：]\s*", "", value, flags=re.IGNORECASE)
    return value.strip()


def percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    sorted_values = sorted(values)
    index = min(len(sorted_values) - 1, round((len(sorted_values) - 1) * q))
    return sorted_values[index]


def stats(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(values),
        "mean": mean(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    if args.output_jsonl.exists() and not args.force:
        raise FileExistsError(f"{args.output_jsonl} exists. Pass --force to overwrite.")
    for path in args.inputs:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.max_total_len < 2:
        raise ValueError("--max-total-len must be at least 2")

    categories = set(args.category or [])
    sources = set(args.source or [])
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    input_records_total = count_arrow_records(args.inputs)

    seen = 0
    written = 0
    skipped_empty = 0
    skipped_filter = 0
    skipped_too_long = 0
    prompt_lengths: list[int] = []
    answer_lengths: list[int] = []
    total_lengths: list[int] = []

    with (
        args.output_jsonl.open("w", encoding="utf-8") as handle,
        tqdm(
            iter_arrow_records(args.inputs),
            total=input_records_total,
            desc="prepare-jsonl",
            unit="record",
            dynamic_ncols=True,
        ) as progress,
    ):
        for record in progress:
            seen += 1
            if seen % 100 == 0:
                progress.set_postfix(written=written, too_long=skipped_too_long)
            category = normalize_text(record.get("category"))
            source = normalize_text(record.get("source"))
            if categories and category not in categories:
                skipped_filter += 1
                continue
            if sources and source not in sources:
                skipped_filter += 1
                continue

            prompt = normalize_text(record.get("input"))
            answer = strip_think(record.get("output")) if args.answer_mode == "strip_think" else normalize_text(record.get("output"))
            if not prompt or not answer:
                skipped_empty += 1
                continue

            if args.chat_format == "moonlight":
                prompt_ids, answer_ids = tokenize_moonlight_chat_pair(tokenizer, prompt, answer)
            elif args.chat_format == "llama_base":
                prompt_ids, answer_ids = tokenize_completion_pair(tokenizer, prompt, answer)
            elif args.chat_format == "llama_instruct":
                prompt_ids, answer_ids = tokenize_instruct_chat_pair(tokenizer, prompt, answer)
            else:
                prompt_ids = tokenizer(format_chat_prompt(prompt), add_special_tokens=False)["input_ids"]
                answer_ids = tokenizer(format_chat_answer(answer), add_special_tokens=False)["input_ids"]
            total_len = len(prompt_ids) + len(answer_ids)
            if not prompt_ids or not answer_ids:
                skipped_empty += 1
                continue
            if total_len > args.max_total_len:
                skipped_too_long += 1
                continue

            prompt_lengths.append(len(prompt_ids))
            answer_lengths.append(len(answer_ids))
            total_lengths.append(total_len)
            handle.write(
                json.dumps(
                    {
                        "id": f"acereason_{written:08d}",
                        "source_index": seen - 1,
                        "category": category,
                        "source": source,
                        "prompt": prompt,
                        "answer": answer,
                        "answer_mode": args.answer_mode,
                        "prompt_tokens": len(prompt_ids),
                        "answer_tokens": len(answer_ids),
                        "total_tokens": total_len,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
            if args.max_records and written >= args.max_records:
                break

    metadata = {
        "input_files": [str(path) for path in args.inputs],
        "output_jsonl": str(args.output_jsonl),
        "model": args.model,
        "max_total_len": args.max_total_len,
        "chat_format": args.chat_format,
        "length_policy": "skip_overlong",
        "answer_mode": args.answer_mode,
        "input_records_total": input_records_total,
        "seen": seen,
        "written": written,
        "skipped_empty": skipped_empty,
        "skipped_filter": skipped_filter,
        "skipped_too_long": skipped_too_long,
        "prompt_tokens": stats(prompt_lengths),
        "answer_tokens": stats(answer_lengths),
        "total_tokens": stats(total_lengths),
        "total_answer_tokens": sum(answer_lengths),
    }
    meta_path = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".metadata.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
