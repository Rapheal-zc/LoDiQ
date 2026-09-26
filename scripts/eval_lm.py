from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from lodiq.models.compat import (
    is_moonlight_model,
    maybe_patch_moonlight_before_load,
)
from lodiq.models.runtime import load_causal_lm, load_tokenizer, pick_dtype
from lodiq.models.checkpoint import CheckpointKind, classify_checkpoint
from scripts.lm_eval_local_tasks import (
    DEFAULT_DATA_ROOT,
    DEFAULT_TASKS,
    build_local_tasks,
    validate_task_names,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a BF16 or LoDiQ 4-bit checkpoint with lm-evaluation-harness."
    )
    parser.add_argument("--model", required=True, help="Base or quantized Hugging Face checkpoint directory.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON file for raw harness results and the comparable task-score summary.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        help="Subset of the six bundled local zero-shot tasks.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("LODIQ_LM_EVAL_DATA_ROOT", DEFAULT_DATA_ROOT)),
        help="Directory containing the locally downloaded lm-eval datasets.",
    )
    parser.add_argument(
        "--num-fewshot",
        type=int,
        choices=(0,),
        default=0,
        help="Fixed at zero so every default run is a zero-shot evaluation.",
    )
    parser.add_argument(
        "--batch-size",
        default="1",
        help='Fixed batch size or "auto". Start with 1 for large remote-code checkpoints.',
    )
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--limit", type=float, default=None, help="Test-only cap per task; omit for formal results.")
    parser.add_argument("--bootstrap-iters", type=int, default=100000)
    parser.add_argument("--device-map", default=None, help="Optional Transformers device map, for example auto.")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def parse_batch_size(value: str) -> int | str:
    try:
        parsed = int(value)
    except ValueError:
        if value != "auto" and not value.startswith("auto:"):
            raise ValueError('batch size must be a positive integer, "auto", or "auto:N"') from None
        return value
    if parsed < 1:
        raise ValueError("batch size must be positive")
    return parsed


def load_model_and_tokenizer(args: argparse.Namespace):
    model_path = Path(args.model)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    maybe_patch_moonlight_before_load(str(model_path))
    tokenizer = load_tokenizer(str(model_path), trust_remote_code=args.trust_remote_code)
    checkpoint_format = classify_checkpoint(model_path)
    print(f"checkpoint_kind={checkpoint_format.kind} checkpoint_backend={checkpoint_format.backend or 'hf'}")
    target_device = torch.device("cuda") if torch.cuda.is_available() and args.device_map is None else None
    model = load_causal_lm(
        str(model_path),
        pick_dtype(args.dtype),
        args.trust_remote_code,
        target_device,
        args.device_map,
    )
    if is_moonlight_model(model):
        # These six tasks only score full prompt/continuation pairs. Caching cannot change
        # their logits and triggers obsolete cache APIs in Moonlight's remote model code.
        model.config.use_cache = False
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            generation_config.use_cache = False
    model.eval()
    return model, tokenizer


def import_harness():
    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Run python -m pip install -r requirements.txt."
        ) from exc
    return evaluator, HFLM


def extract_primary_metrics(results: dict[str, Any], requested_tasks: list[str]) -> tuple[dict[str, float], float]:
    task_metrics: dict[str, float] = {}
    for task in requested_tasks:
        task_result = results.get("results", {}).get(task, {})
        for metric in ("acc_norm,none", "acc,none"):
            value = task_result.get(metric)
            if isinstance(value, (float, int)):
                task_metrics[task] = float(value)
                break
    if len(task_metrics) != len(requested_tasks):
        missing = sorted(set(requested_tasks) - set(task_metrics))
        raise RuntimeError("Missing acc_norm/acc for task(s): " + ", ".join(missing))
    return task_metrics, sum(task_metrics.values()) / len(task_metrics)


def json_default(value: Any) -> Any:
    """Serialize lm-eval task callables retained in its task-config metadata."""

    if callable(value):
        module = getattr(value, "__module__", None)
        qualname = getattr(value, "__qualname__", None)
        if module and qualname:
            return f"{module}.{qualname}"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    item = getattr(value, "item", None)
    if callable(item):
        scalar = item()
        if scalar is not value:
            return scalar
    return str(value)


def build_payload(
    results: dict[str, Any],
    args: argparse.Namespace,
    task_metrics: dict[str, float],
    average: float,
) -> dict[str, Any]:
    payload = dict(results)
    payload["lodiq_lm_eval"] = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "model": str(Path(args.model).resolve()),
        "checkpoint_kind": classify_checkpoint(args.model).kind,
        "checkpoint_backend": classify_checkpoint(args.model).backend,
        "quantized_checkpoint": classify_checkpoint(args.model).kind is CheckpointKind.FOUR_BIT,
        "tasks": args.tasks,
        "data_root": str(args.data_root.expanduser().resolve()),
        "dataset_mode": "local_offline",
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "max_batch_size": args.max_batch_size,
        "limit": args.limit,
        "bootstrap_iters": args.bootstrap_iters,
        "apply_chat_template": args.apply_chat_template,
        "seed": args.seed,
        "primary_metrics": task_metrics,
        "average": average,
    }
    return payload


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    batch_size = parse_batch_size(args.batch_size)
    task_names = validate_task_names(args.tasks)
    # All task data and model artifacts are local. Fail rather than silently reaching Hugging Face.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    evaluator, HFLM = import_harness()
    tasks = build_local_tasks(args.data_root, task_names)

    model, tokenizer = load_model_and_tokenizer(args)
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_batch_size=args.max_batch_size,
        trust_remote_code=args.trust_remote_code,
    )
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        batch_size=batch_size,
        max_batch_size=args.max_batch_size,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
        apply_chat_template=args.apply_chat_template,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no results on this process")
    task_metrics, average = extract_primary_metrics(results, task_names)
    payload = build_payload(results, args, task_metrics, average)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )

    print("primary_metrics=" + json.dumps(task_metrics, sort_keys=True))
    print(f"average={average:.6f}")
    print(f"results={args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"lm-eval failed: {exc}", file=sys.stderr)
        raise
