"""Strict checkpoint classification for LoDiQ evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lodiq.models.packed import PACKED_METADATA, PACKED_WEIGHTS, RTN_METADATA, RTN_WEIGHTS


class CheckpointKind(StrEnum):
    BF16 = "bf16"
    FOUR_BIT = "4bit"


class FourBitBackend(StrEnum):
    LODIQ_PACKED = "lodiq_packed"


@dataclass(frozen=True)
class CheckpointFormat:
    kind: CheckpointKind
    backend: FourBitBackend | None = None


def classify_checkpoint(model_path: str | Path) -> CheckpointFormat:
    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    packed_pairs = ((PACKED_METADATA, PACKED_WEIGHTS), (RTN_METADATA, RTN_WEIGHTS))
    packed_count = sum(int((path / meta).is_file() or (path / weights).is_file()) for meta, weights in packed_pairs)
    if packed_count:
        if packed_count != 1:
            raise RuntimeError(f"Checkpoint contains multiple LoDiQ packed formats: {path}")
        for meta, weights in packed_pairs:
            if (path / meta).is_file() or (path / weights).is_file():
                if not (path / meta).is_file() or not (path / weights).is_file():
                    raise RuntimeError(f"Incomplete LoDiQ packed checkpoint: {meta}/{weights}")
        return CheckpointFormat(CheckpointKind.FOUR_BIT, FourBitBackend.LODIQ_PACKED)
    return CheckpointFormat(CheckpointKind.BF16)
