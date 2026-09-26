"""Local, offline definitions for the six bundled zero-shot lm-eval tasks."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_TASKS = (
    "piqa",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "lambada_openai",
)

DEFAULT_DATA_ROOT = Path("data/lm_eval_hf")

_REQUIRED_FILES = {
    "piqa": (
        "piqa/physicaliqa-train-dev/train.jsonl",
        "piqa/physicaliqa-train-dev/train-labels.lst",
        "piqa/physicaliqa-train-dev/dev.jsonl",
        "piqa/physicaliqa-train-dev/dev-labels.lst",
    ),
    "hellaswag": (
        "hellaswag/data/train-00000-of-00001.parquet",
        "hellaswag/data/validation-00000-of-00001.parquet",
    ),
    "arc_easy": (
        "ai2_arc/ARC-Easy/train-00000-of-00001.parquet",
        "ai2_arc/ARC-Easy/validation-00000-of-00001.parquet",
        "ai2_arc/ARC-Easy/test-00000-of-00001.parquet",
    ),
    "arc_challenge": (
        "ai2_arc/ARC-Challenge/train-00000-of-00001.parquet",
        "ai2_arc/ARC-Challenge/validation-00000-of-00001.parquet",
        "ai2_arc/ARC-Challenge/test-00000-of-00001.parquet",
    ),
    "winogrande": (
        "winogrande/winogrande_xl/train-00000-of-00001.parquet",
        "winogrande/winogrande_xl/validation-00000-of-00001.parquet",
    ),
    "lambada_openai": (
        "lambada_openai/default/test/default.parquet",
    ),
}


def validate_task_names(task_names: list[str]) -> list[str]:
    unknown = sorted(set(task_names) - set(DEFAULT_TASKS))
    if unknown:
        raise ValueError(
            "Only the bundled local task suite is supported: "
            + ", ".join(DEFAULT_TASKS)
            + ". Unknown task(s): "
            + ", ".join(unknown)
        )
    if len(set(task_names)) != len(task_names):
        raise ValueError("Task names must not be repeated")
    return task_names


def validate_data_root(data_root: Path, task_names: list[str]) -> Path:
    resolved_root = data_root.expanduser().resolve()
    missing = [
        resolved_root / relative_path
        for task_name in task_names
        for relative_path in _REQUIRED_FILES[task_name]
        if not (resolved_root / relative_path).is_file()
    ]
    if missing:
        formatted = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Missing local lm-eval dataset files:\n  "
            + formatted
            + "\nSet --data-root to the directory containing the downloaded datasets."
        )
    return resolved_root


def _load_parquet_dataset(*, data_files: dict[str, str], **_: Any):
    from datasets import load_dataset

    return load_dataset("parquet", data_files=data_files)


def _load_piqa_split(jsonl_path: str, labels_path: str):
    from datasets import Dataset

    docs: list[dict[str, Any]] = []
    with Path(jsonl_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                docs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid PIQA JSONL at {jsonl_path}:{line_number}") from exc

    labels = [line.strip() for line in Path(labels_path).read_text(encoding="utf-8").splitlines()]
    if len(docs) != len(labels):
        raise ValueError(
            f"PIQA example/label count mismatch: {jsonl_path} has {len(docs)} examples, "
            f"but {labels_path} has {len(labels)} labels"
        )
    for doc, label in zip(docs, labels, strict=True):
        if label not in {"0", "1"}:
            raise ValueError(f"PIQA labels must be 0 or 1, got {label!r} in {labels_path}")
        doc["label"] = int(label)
    return Dataset.from_list(docs)


def _load_piqa_dataset(
    *,
    train_jsonl: str,
    train_labels: str,
    validation_jsonl: str,
    validation_labels: str,
    **_: Any,
):
    from datasets import DatasetDict

    return DatasetDict(
        {
            "train": _load_piqa_split(train_jsonl, train_labels),
            "validation": _load_piqa_split(validation_jsonl, validation_labels),
        }
    )


def _preprocess_hellaswag_text(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def process_hellaswag_docs(dataset):
    """Match lm-eval's built-in HellaSwag document normalization exactly."""

    def process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        context = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        return {
            "query": _preprocess_hellaswag_text(doc["activity_label"] + ": " + context),
            "choices": [_preprocess_hellaswag_text(ending) for ending in doc["endings"]],
            "gold": int(doc["label"]),
        }

    return dataset.map(process_doc)


def winogrande_doc_to_text(doc: dict[str, Any]) -> int:
    return {"1": 0, "2": 1}[doc["answer"]]


def winogrande_doc_to_target(doc: dict[str, Any]) -> str:
    blank_end = doc["sentence"].index("_") + 1
    return doc["sentence"][blank_end:].strip()


def winogrande_doc_to_choice(doc: dict[str, Any]) -> list[str]:
    blank_start = doc["sentence"].index("_")
    return [doc["sentence"][:blank_start] + option for option in (doc["option1"], doc["option2"])]


def _multiple_choice_metrics() -> list[dict[str, Any]]:
    return [
        {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
        {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
    ]


def _accuracy_metric() -> list[dict[str, Any]]:
    return [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}]


def _parquet_files(data_root: Path, relative_files: dict[str, str]) -> dict[str, str]:
    return {split: str(data_root / relative_path) for split, relative_path in relative_files.items()}


def _materialize_piqa_parquet(data_root: Path) -> dict[str, str]:
    """Convert PIQA's paired JSONL/label files to the standard parquet API."""
    cache_dir = Path(tempfile.gettempdir()) / "lodiq_lm_eval_piqa"
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train": cache_dir / "train.parquet",
        "validation": cache_dir / "validation.parquet",
    }
    if not all(path.is_file() for path in files.values()):
        train = _load_piqa_split(
            str(data_root / "piqa/physicaliqa-train-dev/train.jsonl"),
            str(data_root / "piqa/physicaliqa-train-dev/train-labels.lst"),
        )
        validation = _load_piqa_split(
            str(data_root / "piqa/physicaliqa-train-dev/dev.jsonl"),
            str(data_root / "piqa/physicaliqa-train-dev/dev-labels.lst"),
        )
        train.to_parquet(files["train"])
        validation.to_parquet(files["validation"])
    return {split: str(path) for split, path in files.items()}


def build_local_tasks(data_root: Path, task_names: list[str]):
    """Build lm-eval tasks that use only files beneath ``data_root``."""

    from lm_eval.api.task import ConfigurableTask

    task_names = validate_task_names(task_names)
    data_root = validate_data_root(data_root, task_names)

    configs: dict[str, dict[str, Any]] = {
        "piqa": {
            "task": "piqa",
            "dataset_path": "parquet",
            "dataset_kwargs": {
                "data_files": _materialize_piqa_parquet(data_root),
            },
            "output_type": "multiple_choice",
            "training_split": "train",
            "validation_split": "validation",
            "doc_to_text": "Question: {{goal}}\nAnswer:",
            "doc_to_target": "label",
            "doc_to_choice": "{{[sol1, sol2]}}",
            "should_decontaminate": True,
            "doc_to_decontamination_query": "goal",
            "metric_list": _multiple_choice_metrics(),
            "metadata": {"version": 1.0},
        },
        "hellaswag": {
            "task": "hellaswag",
            "dataset_path": "local/hellaswag",
            "custom_dataset": _load_parquet_dataset,
            "dataset_kwargs": {
                "data_files": _parquet_files(
                    data_root,
                    {
                        "train": "hellaswag/data/train-00000-of-00001.parquet",
                        "validation": "hellaswag/data/validation-00000-of-00001.parquet",
                    },
                )
            },
            "output_type": "multiple_choice",
            "training_split": "train",
            "validation_split": "validation",
            "process_docs": process_hellaswag_docs,
            "doc_to_text": "{{query}}",
            "doc_to_target": "{{label}}",
            "doc_to_choice": "choices",
            "metric_list": _multiple_choice_metrics(),
            "metadata": {"version": 1.0},
        },
        "arc_easy": {
            "task": "arc_easy",
            "dataset_path": "local/ai2_arc",
            "dataset_name": "ARC-Easy",
            "custom_dataset": _load_parquet_dataset,
            "dataset_kwargs": {
                "data_files": _parquet_files(
                    data_root,
                    {
                        "train": "ai2_arc/ARC-Easy/train-00000-of-00001.parquet",
                        "validation": "ai2_arc/ARC-Easy/validation-00000-of-00001.parquet",
                        "test": "ai2_arc/ARC-Easy/test-00000-of-00001.parquet",
                    },
                )
            },
            "output_type": "multiple_choice",
            "training_split": "train",
            "validation_split": "validation",
            "test_split": "test",
            "doc_to_text": "Question: {{question}}\nAnswer:",
            "doc_to_target": "{{choices.label.index(answerKey)}}",
            "doc_to_choice": "{{choices.text}}",
            "should_decontaminate": True,
            "doc_to_decontamination_query": "Question: {{question}}\nAnswer:",
            "metric_list": _multiple_choice_metrics(),
            "metadata": {"version": 1.0},
        },
        "arc_challenge": {
            "task": "arc_challenge",
            "dataset_path": "local/ai2_arc",
            "dataset_name": "ARC-Challenge",
            "custom_dataset": _load_parquet_dataset,
            "dataset_kwargs": {
                "data_files": _parquet_files(
                    data_root,
                    {
                        "train": "ai2_arc/ARC-Challenge/train-00000-of-00001.parquet",
                        "validation": "ai2_arc/ARC-Challenge/validation-00000-of-00001.parquet",
                        "test": "ai2_arc/ARC-Challenge/test-00000-of-00001.parquet",
                    },
                )
            },
            "output_type": "multiple_choice",
            "training_split": "train",
            "validation_split": "validation",
            "test_split": "test",
            "doc_to_text": "Question: {{question}}\nAnswer:",
            "doc_to_target": "{{choices.label.index(answerKey)}}",
            "doc_to_choice": "{{choices.text}}",
            "should_decontaminate": True,
            "doc_to_decontamination_query": "Question: {{question}}\nAnswer:",
            "metric_list": _multiple_choice_metrics(),
            "metadata": {"version": 1.0},
        },
        "winogrande": {
            "task": "winogrande",
            "dataset_path": "local/winogrande",
            "dataset_name": "winogrande_xl",
            "custom_dataset": _load_parquet_dataset,
            "dataset_kwargs": {
                "data_files": _parquet_files(
                    data_root,
                    {
                        "train": "winogrande/winogrande_xl/train-00000-of-00001.parquet",
                        "validation": "winogrande/winogrande_xl/validation-00000-of-00001.parquet",
                    },
                )
            },
            "output_type": "multiple_choice",
            "training_split": "train",
            "validation_split": "validation",
            "doc_to_text": winogrande_doc_to_text,
            "doc_to_target": winogrande_doc_to_target,
            "doc_to_choice": winogrande_doc_to_choice,
            "should_decontaminate": True,
            "doc_to_decontamination_query": "sentence",
            "metric_list": _accuracy_metric(),
            "metadata": {"version": 1.0},
        },
        "lambada_openai": {
            "task": "lambada_openai",
            "dataset_path": "local/lambada_openai",
            "dataset_name": "default",
            "custom_dataset": _load_parquet_dataset,
            "dataset_kwargs": {
                "data_files": _parquet_files(
                    data_root,
                    {"test": "lambada_openai/default/test/default.parquet"},
                )
            },
            "output_type": "loglikelihood",
            "test_split": "test",
            "doc_to_text": "{{text.split(' ')[:-1]|join(' ')}}",
            "doc_to_target": "{{' '+text.split(' ')[-1]}}",
            "should_decontaminate": True,
            "doc_to_decontamination_query": "{{text}}",
            "metric_list": [
                {"metric": "perplexity", "aggregation": "perplexity", "higher_is_better": False},
                {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
            ],
            "metadata": {"version": 1.0},
        },
    }
    for config in configs.values():
        if "custom_dataset" in config:
            config.pop("custom_dataset")
            config["dataset_path"] = "parquet"
            config["dataset_name"] = None
    return [ConfigurableTask(config=configs[task_name]) for task_name in task_names]
