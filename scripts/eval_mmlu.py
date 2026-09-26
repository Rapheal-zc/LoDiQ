from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lodiq.models.checkpoint import classify_checkpoint
from scripts.eval_lm import json_default, load_model_and_tokenizer, parse_batch_size


OFFICIAL_MMLU_DATASET = "cais/mmlu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate standard five-shot MMLU with lm-evaluation-harness."
    )
    parser.add_argument("--model", required=True, help="Base or packed Hugging Face checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON result file.")
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional subject names without the mmlu_ prefix; omit for all 57 subjects.",
    )
    parser.add_argument("--num-fewshot", type=int, default=5)
    parser.add_argument("--batch-size", default="1")
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--limit", type=float, default=None, help="Test-only cap per subject.")
    parser.add_argument("--bootstrap-iters", type=int, default=100000)
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offline", action="store_true", help="Require already cached MMLU data.")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def requested_tasks(subjects: list[str] | None) -> list[str]:
    if subjects is None:
        return ["mmlu"]
    cleaned: list[str] = []
    for subject in subjects:
        name = subject.removeprefix("mmlu_")
        if not name or name in cleaned:
            raise ValueError("MMLU subjects must be non-empty and unique")
        cleaned.append(name)
    return [f"mmlu_{subject}" for subject in cleaned]


def extract_accuracy(entry: dict[str, Any]) -> float | None:
    value = entry.get("acc,none")
    return float(value) if isinstance(value, (float, int)) else None


def validate_mmlu_results_dataset(results: dict[str, Any]) -> None:
    """Reject a run if lm-eval resolved MMLU to a non-official dataset source."""
    dataset_paths = {
        config.get("dataset_path")
        for name, config in results.get("configs", {}).items()
        if name.startswith("mmlu_") and isinstance(config, dict) and config.get("dataset_path")
    }
    if dataset_paths != {OFFICIAL_MMLU_DATASET}:
        raise RuntimeError(
            "LoDiQ's official MMLU protocol requires "
            f"dataset_path={OFFICIAL_MMLU_DATASET!r}, but lm-eval resolved {sorted(dataset_paths)!r}."
        )


def summarize_mmlu(results: dict[str, Any]) -> dict[str, Any]:
    subject_accuracies = {
        name.removeprefix("mmlu_"): accuracy
        for name, entry in results.get("results", {}).items()
        if name.startswith("mmlu_") and (accuracy := extract_accuracy(entry)) is not None
    }
    category_accuracies = {
        name.removeprefix("mmlu_"): accuracy
        for name, entry in results.get("groups", {}).items()
        if name.startswith("mmlu_") and (accuracy := extract_accuracy(entry)) is not None
    }
    overall = extract_accuracy(results.get("groups", {}).get("mmlu", {}))
    if overall is None and subject_accuracies:
        samples = results.get("n-samples", {})
        weighted_total = 0.0
        total_samples = 0
        for subject, accuracy in subject_accuracies.items():
            count_entry = samples.get(f"mmlu_{subject}", {})
            count = count_entry.get("effective", count_entry.get("original", 0))
            if isinstance(count, int) and count > 0:
                weighted_total += accuracy * count
                total_samples += count
        if total_samples:
            overall = weighted_total / total_samples
    if overall is None:
        raise RuntimeError("lm-eval results did not contain an MMLU accuracy")
    return {
        "accuracy": overall,
        "category_accuracies": dict(sorted(category_accuracies.items())),
        "subject_accuracies": dict(sorted(subject_accuracies.items())),
    }


def main() -> int:
    args = parse_args()
    if args.num_fewshot < 0:
        raise ValueError("num_fewshot must be non-negative")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    batch_size = parse_batch_size(args.batch_size)
    task_names = requested_tasks(args.subjects)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    model, tokenizer = load_model_and_tokenizer(args)
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_batch_size=args.max_batch_size,
        trust_remote_code=args.trust_remote_code,
    )
    task_manager = TaskManager()
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=task_names,
        task_manager=task_manager,
        num_fewshot=args.num_fewshot,
        batch_size=batch_size,
        max_batch_size=args.max_batch_size,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no results")
    validate_mmlu_results_dataset(results)
    summary = summarize_mmlu(results)
    checkpoint = classify_checkpoint(args.model)
    payload = dict(results)
    payload["lodiq_mmlu"] = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "model": str(Path(args.model).resolve()),
        "checkpoint_kind": checkpoint.kind,
        "checkpoint_backend": checkpoint.backend,
        "tasks": task_names,
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "max_batch_size": args.max_batch_size,
        "limit": args.limit,
        "bootstrap_iters": args.bootstrap_iters,
        "seed": args.seed,
        **summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(f"mmlu_accuracy={summary['accuracy']:.6f}")
    print(f"subjects={len(summary['subject_accuracies'])}")
    print(f"results={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
