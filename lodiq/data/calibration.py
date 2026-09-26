"""Local calibration-sequence loading with no external project dependency."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import torch


def _load_json_random_windows(
    tokenizer,
    source: Path,
    *,
    n_samples: int,
    seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    """Match LoDiQ's formal local-JSON calibration protocol exactly."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=str(source), split="train")
    rng = random.Random(seed)
    batches: list[torch.Tensor] = []
    for _ in range(n_samples):
        while True:
            row = dataset[rng.randint(0, len(dataset) - 1)]
            encoded = tokenizer(row["text"], return_tensors="pt").input_ids
            if encoded.shape[1] > seq_len:
                break
        start = rng.randint(0, encoded.shape[1] - seq_len - 1)
        batches.append(encoded[:, start : start + seq_len])
    return batches


def _as_sequences(value) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        if value.dim() == 1:
            return [value.long()]
        if value.dim() == 2:
            return [row.long() for row in value]
    if isinstance(value, dict):
        for key in ("input_ids", "inputs", "sequences", "data"):
            if key in value:
                found = _as_sequences(value[key])
                if found:
                    return found
    if isinstance(value, (list, tuple)):
        result: list[torch.Tensor] = []
        for item in value:
            result.extend(_as_sequences(item))
        return result
    return []


def load_calibration_batches(
    tokenizer,
    path: str | Path,
    *,
    n_samples: int,
    seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    """Read a local tensor/JSONL/text calibration set and return padded batches."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Calibration data not found: {source}")
    if source.name.endswith(".json.gz"):
        return _load_json_random_windows(
            tokenizer,
            source,
            n_samples=n_samples,
            seq_len=seq_len,
            seed=seed,
        )
    sequences: list[torch.Tensor] = []
    if source.suffix == ".pt":
        sequences = _as_sequences(torch.load(source, map_location="cpu", weights_only=False))
    elif source.suffix in {".jsonl", ".json"}:
        rows = json.loads(source.read_text(encoding="utf-8")) if source.suffix == ".json" else None
        if rows is None:
            rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            if isinstance(row, str):
                text = row
            else:
                text = str(row.get("text") or (str(row.get("prompt", "")) + str(row.get("answer", ""))))
            encoded = tokenizer(text, add_special_tokens=True, truncation=True, max_length=seq_len)
            if encoded.get("input_ids"):
                sequences.append(torch.tensor(encoded["input_ids"], dtype=torch.long))
    else:
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                encoded = tokenizer(line, add_special_tokens=True, truncation=True, max_length=seq_len)
                if encoded.get("input_ids"):
                    sequences.append(torch.tensor(encoded["input_ids"], dtype=torch.long))
    if not sequences:
        raise RuntimeError(f"Calibration data contains no token sequences: {source}")
    rng = random.Random(seed)
    if len(sequences) > n_samples:
        sequences = rng.sample(sequences, n_samples)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batches = []
    for sequence in sequences:
        sequence = sequence[:seq_len]
        if sequence.numel() < seq_len:
            sequence = torch.nn.functional.pad(sequence, (0, seq_len - sequence.numel()), value=int(pad_id or 0))
        batches.append(sequence.unsqueeze(0))
    return batches
