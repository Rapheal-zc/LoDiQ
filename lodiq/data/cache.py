from __future__ import annotations

from pathlib import Path

import torch

from lodiq.io import load_json


TOPK_REMAINDER_CACHE_MODE = "topk_remainder"
TOPK_REMAINDER_CACHE_KIND = "structured_fullseq_topk_remainder"
TOPK_REMAINDER_CACHE_FORMAT = "lodiq_topk_remainder_v1"

# Read compatibility for caches produced before the public terminology changed
# from "tail" to "remainder".  Do not use these names for newly written data.
LEGACY_TOPK_TAIL_CACHE_MODE = "topk_tail"
LEGACY_TOPK_TAIL_CACHE_KIND = "structured_fullseq_topk_tail"
LEGACY_TOPK_TAIL_CACHE_FORMAT = "lodiq_topk_tail_v1"
TOPK_TAIL_CACHE_FORMAT = LEGACY_TOPK_TAIL_CACHE_FORMAT


def _with_canonical_target_field(sample: dict[str, object]) -> dict[str, object]:
    if "topk_remainder_log_probs" in sample:
        return sample
    legacy = sample.get("topk_tail_log_probs")
    if legacy is None:
        return sample
    canonical = dict(sample)
    canonical["topk_remainder_log_probs"] = legacy
    return canonical


def load_cache_samples(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, weights_only=False, map_location="cpu")
    return [_with_canonical_target_field(sample) for sample in payload["samples"]]


def load_cache_info(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    payload = torch.load(path, weights_only=False, map_location="cpu")
    return dict(payload.get("info", {}))


def load_cache_metadata(cache_dir: Path) -> dict[str, object]:
    path = cache_dir / "metadata.json"
    if not path.exists():
        return {}
    return load_json(path)


def validate_topk_remainder_cache_info(info: dict[str, object], split: str) -> None:
    """Validate a compact target cache, including the legacy equivalent schema."""
    schema = (
        info.get("cache_mode"),
        info.get("cache_kind"),
        info.get("cache_format"),
    )
    current_schema = (
        TOPK_REMAINDER_CACHE_MODE,
        TOPK_REMAINDER_CACHE_KIND,
        TOPK_REMAINDER_CACHE_FORMAT,
    )
    legacy_schema = (
        LEGACY_TOPK_TAIL_CACHE_MODE,
        LEGACY_TOPK_TAIL_CACHE_KIND,
        LEGACY_TOPK_TAIL_CACHE_FORMAT,
    )
    if schema != current_schema and schema != legacy_schema:
        raise RuntimeError(
            f"Unsupported {split} compact-target cache schema {schema!r}; "
            "rebuild it with top-k-plus-remainder targets."
        )
    top_k = info.get("top_k")
    if not isinstance(top_k, int) or top_k < 1:
        raise RuntimeError(f"{split} cache has invalid top_k={top_k!r}")


def validate_topk_tail_cache_info(info: dict[str, object], split: str) -> None:
    """Deprecated alias for :func:`validate_topk_remainder_cache_info`."""
    validate_topk_remainder_cache_info(info, split)


def save_cache_split(
    path: Path,
    info: dict[str, object],
    samples: list[dict[str, object]],
    force: bool,
) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists. Pass --force to overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"info": info, "samples": samples}, path)
