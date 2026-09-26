from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from lodiq.models.checkpoint import classify_checkpoint
from lodiq.models.runtime import model_input_device
from scripts.eval_lm import load_model_and_tokenizer


PPL_DATASETS = ("wikitext2", "c4")
C4_FORMAL_SAMPLES = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate WikiText-2 or C4 perplexity for a BF16 or LoDiQ 4-bit checkpoint."
    )
    parser.add_argument("--model", required=True, help="Base or packed Hugging Face checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON result file.")
    parser.add_argument("--dataset", choices=PPL_DATASETS, default="wikitext2")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional block cap for smoke tests; formal C4 uses 256 blocks and WikiText-2 uses all blocks.",
    )
    parser.add_argument("--seed", type=int, default=0, help="C4 document/window sampling seed.")
    parser.add_argument("--dataset-path", default=None, help="Optional Hugging Face dataset path override.")
    parser.add_argument("--dataset-name", default=None, help="Optional Hugging Face dataset config override.")
    parser.add_argument("--dataset-split", default=None, help="Optional dataset split override.")
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--c4-data-file",
        type=Path,
        default=None,
        help="Optional local C4 validation JSON/JSON.GZ file; avoids downloading the standard shard.",
    )
    parser.add_argument("--offline", action="store_true", help="Require already cached or local data.")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def perplexity_from_totals(total_nll: float, token_count: int) -> float:
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    return math.exp(total_nll / token_count)


def _load_dataset(args: argparse.Namespace):
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset

    cache_dir = str(args.dataset_cache_dir.expanduser()) if args.dataset_cache_dir else None
    if args.dataset == "wikitext2":
        path = args.dataset_path or "Salesforce/wikitext"
        name = args.dataset_name or "wikitext-2-raw-v1"
        split = args.dataset_split or "test"
        dataset = load_dataset(path, name, split=split, cache_dir=cache_dir)
        return dataset, {"path": path, "name": name, "split": split}

    split = args.dataset_split or "validation"
    if args.c4_data_file is not None:
        data_file = args.c4_data_file.expanduser().resolve()
        if not data_file.is_file():
            raise FileNotFoundError(f"C4 data file not found: {data_file}")
        dataset = load_dataset(
            "json",
            data_files={split: str(data_file)},
            split=split,
            cache_dir=cache_dir,
        )
        return dataset, {"path": "json", "name": None, "split": split, "data_file": str(data_file)}

    path = args.dataset_path or "allenai/c4"
    name = args.dataset_name
    data_files = {split: "en/c4-validation.00000-of-00008.json.gz"}
    dataset = load_dataset(
        path,
        name,
        data_files=data_files,
        split=split,
        cache_dir=cache_dir,
    )
    return dataset, {"path": path, "name": name, "split": split, "data_files": data_files}


def _require_text_column(dataset, dataset_name: str) -> None:
    if "text" not in dataset.column_names:
        raise ValueError(f"{dataset_name} dataset must contain a text column, got {dataset.column_names}")


def prepare_wikitext_blocks(dataset, tokenizer, sequence_length: int, max_samples: int | None) -> torch.Tensor:
    _require_text_column(dataset, "WikiText-2")
    encoded = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", verbose=False).input_ids
    available_samples = encoded.numel() // sequence_length
    sample_count = min(available_samples, max_samples) if max_samples is not None else available_samples
    if sample_count <= 0:
        raise ValueError(
            f"WikiText-2 has {encoded.numel()} tokens, fewer than one {sequence_length}-token block"
        )
    return encoded.reshape(-1)[: sample_count * sequence_length].view(sample_count, sequence_length)


def sample_c4_blocks(
    dataset,
    tokenizer,
    sequence_length: int,
    sample_count: int,
    seed: int,
) -> torch.Tensor:
    _require_text_column(dataset, "C4")
    if sample_count <= 0:
        raise ValueError("C4 sample_count must be positive")
    rng = random.Random(seed)
    blocks: list[torch.Tensor] = []
    attempts = 0
    max_attempts = max(1000, sample_count * 1000)
    while len(blocks) < sample_count and attempts < max_attempts:
        attempts += 1
        row = dataset[rng.randrange(len(dataset))]
        encoded = tokenizer(row["text"], return_tensors="pt", verbose=False).input_ids
        if encoded.shape[1] <= sequence_length:
            continue
        start = rng.randint(0, encoded.shape[1] - sequence_length - 1)
        blocks.append(encoded[0, start : start + sequence_length])
    if len(blocks) != sample_count:
        raise RuntimeError(
            f"Could only sample {len(blocks)} C4 blocks after {attempts} attempts; "
            "check that the validation file contains sufficiently long documents"
        )
    return torch.stack(blocks)


def load_perplexity_blocks(
    args: argparse.Namespace,
    tokenizer,
) -> tuple[torch.Tensor, dict[str, Any], str]:
    dataset, dataset_metadata = _load_dataset(args)
    if args.dataset == "wikitext2":
        blocks = prepare_wikitext_blocks(dataset, tokenizer, args.sequence_length, args.max_samples)
        protocol = "concatenate text with double newlines; all non-overlapping next-token blocks"
    else:
        sample_count = args.max_samples or C4_FORMAL_SAMPLES
        blocks = sample_c4_blocks(dataset, tokenizer, args.sequence_length, sample_count, args.seed)
        protocol = "fixed-seed random document/window sampling from C4 validation shard"
    return blocks, dataset_metadata, protocol


@torch.inference_mode()
def evaluate_perplexity(
    model: torch.nn.Module,
    blocks: torch.Tensor,
    dataset_name: str,
) -> tuple[float, int]:
    if blocks.dim() != 2 or blocks.shape[1] < 2:
        raise ValueError(f"blocks must have shape [N, sequence_length>=2], got {tuple(blocks.shape)}")
    device = model_input_device(model)
    total_nll = 0.0
    token_count = 0
    for block in tqdm(blocks, desc=f"{dataset_name} PPL"):
        block = block.unsqueeze(0).to(device)
        logits = model(input_ids=block, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            block[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_nll += loss.float().item()
        token_count += block.numel() - block.shape[0]
    return perplexity_from_totals(total_nll, token_count), token_count


def main() -> int:
    args = parse_args()
    if args.sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("max_samples must be positive")
    if args.c4_data_file is not None and args.dataset != "c4":
        raise ValueError("--c4-data-file requires --dataset c4")

    model, tokenizer = load_model_and_tokenizer(args)
    blocks, dataset_metadata, protocol = load_perplexity_blocks(args, tokenizer)
    started = time.perf_counter()
    perplexity, token_count = evaluate_perplexity(model, blocks, args.dataset)
    elapsed_seconds = time.perf_counter() - started
    checkpoint = classify_checkpoint(args.model)
    payload = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "model": str(Path(args.model).resolve()),
        "checkpoint_kind": checkpoint.kind,
        "checkpoint_backend": checkpoint.backend,
        "dataset": {"id": args.dataset, **dataset_metadata},
        "protocol": protocol,
        "sequence_length": args.sequence_length,
        "sample_count": blocks.shape[0],
        "scored_token_count": token_count,
        "max_samples": args.max_samples,
        "seed": args.seed if args.dataset == "c4" else None,
        "perplexity": perplexity,
        "elapsed_seconds": elapsed_seconds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"dataset={args.dataset} perplexity={perplexity:.6f}")
    print(f"samples={blocks.shape[0]} scored_tokens={token_count} elapsed_seconds={elapsed_seconds:.2f}")
    print(f"results={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
