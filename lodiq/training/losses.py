from __future__ import annotations

import torch

from lodiq.models.runtime import model_input_device, restore_lodiq_train_mode
from lodiq.training.compact_kl import topk_remainder_kl_loss


def sample_tensors(sample: dict[str, object], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return sample["input_ids"].to(device), sample["target_positions"].to(device).long()


def _teacher_log_probs(sample: dict[str, object]) -> torch.Tensor:
    log_probs = sample.get("topk_remainder_log_probs")
    if log_probs is None:
        log_probs = sample.get("topk_tail_log_probs")
    if not isinstance(log_probs, torch.Tensor):
        raise ValueError(
            "cached top-k-plus-remainder targets are missing; rebuild the teacher cache"
        )
    return log_probs


def _chunked_topk_remainder_loss(
    student_logits: torch.Tensor,
    teacher_indices: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    chunk_tokens: int,
) -> torch.Tensor:
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    token_count = student_logits.shape[0]
    if token_count <= 0:
        raise RuntimeError("top-k-plus-remainder loss received no supervised tokens")
    weighted_loss = None
    for start in range(0, token_count, chunk_tokens):
        end = min(start + chunk_tokens, token_count)
        loss = topk_remainder_kl_loss(
            student_logits[start:end],
            teacher_indices[start:end],
            teacher_log_probs[start:end],
        )
        weighted_loss = loss * (end - start) if weighted_loss is None else weighted_loss + loss * (end - start)
    assert weighted_loss is not None
    return weighted_loss / token_count


def topk_remainder_loss(
    model,
    sample: dict[str, object],
    device: torch.device,
    chunk_tokens: int,
) -> tuple[torch.Tensor, int]:
    input_ids, target_positions = sample_tensors(sample, model_input_device(model, device))
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[0]
    target_positions = target_positions.to(logits.device, non_blocking=True)
    teacher_indices = sample["topk_indices"].to(logits.device, non_blocking=True).long()
    teacher_log_probs = _teacher_log_probs(sample).to(
        logits.device,
        non_blocking=True,
    ).float()
    student_logits = logits.index_select(0, target_positions)
    return _chunked_topk_remainder_loss(
        student_logits,
        teacher_indices,
        teacher_log_probs,
        chunk_tokens,
    ), int(target_positions.numel())


def _collate_topk_remainder_samples(
    samples: list[dict[str, object]],
    device: torch.device,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a physical batch with causal suffix filler and an explicit loss mask.

    We deliberately keep the model attention mask all ones.  The cached samples have
    different lengths; filling each right suffix with ``pad_token_id`` while masking
    that suffix has produced different valid-prefix logits in the legacy Moonlight
    remote model and in the installed SDPA path.  A decoder-only causal model cannot
    attend to a future suffix, so treating the filler as ordinary future tokens keeps
    every original prefix unchanged.  ``target_mask`` is the authoritative mask that
    excludes those filler positions from the distillation loss.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")

    input_rows = [sample["input_ids"].reshape(-1) for sample in samples]
    sequence_lengths = [int(row.numel()) for row in input_rows]
    max_sequence_length = max(sequence_lengths)
    target_length = max(length - 1 for length in sequence_lengths)
    first_indices = samples[0]["topk_indices"]
    if not isinstance(first_indices, torch.Tensor) or first_indices.ndim != 2:
        raise ValueError("cached topk_indices must have shape [tokens, top_k]")
    top_k = int(first_indices.shape[-1])

    input_ids = torch.full(
        (len(samples), max_sequence_length),
        pad_token_id,
        dtype=input_rows[0].dtype,
        device=device,
    )
    attention_mask = torch.ones((len(samples), max_sequence_length), dtype=torch.long, device=device)
    teacher_indices = torch.zeros((len(samples), target_length, top_k), dtype=torch.long, device=device)
    teacher_log_probs = torch.zeros((len(samples), target_length, top_k + 1), dtype=torch.float32, device=device)
    target_mask = torch.zeros((len(samples), target_length), dtype=torch.bool, device=device)

    for batch_index, (sample, input_row) in enumerate(zip(samples, input_rows, strict=True)):
        sequence_length = int(input_row.numel())
        target_positions = sample["target_positions"].reshape(-1).long()
        indices = sample["topk_indices"]
        log_probs = _teacher_log_probs(sample)
        if not isinstance(indices, torch.Tensor):
            raise ValueError("cached top-k indices are missing; rebuild the teacher cache")
        if indices.ndim != 2 or log_probs.shape != (indices.shape[0], top_k + 1) or indices.shape[-1] != top_k:
            raise ValueError("cached top-k-plus-remainder shapes are inconsistent within the batch")
        if target_positions.numel() != indices.shape[0]:
            raise ValueError("target_positions and cached teacher top-k lengths differ")
        if target_positions.numel() and int(target_positions.max()) >= target_length:
            raise ValueError("target_positions exceed the padded loss range")

        input_ids[batch_index, :sequence_length] = input_row.to(device, non_blocking=True)
        positions = target_positions.to(device, non_blocking=True)
        teacher_indices[batch_index, positions] = indices.to(device, dtype=torch.long, non_blocking=True)
        teacher_log_probs[batch_index, positions] = log_probs.to(device, dtype=torch.float32, non_blocking=True)
        target_mask[batch_index, positions] = True

    return input_ids, attention_mask, teacher_indices, teacher_log_probs, target_mask


def batched_topk_remainder_loss(
    model,
    samples: list[dict[str, object]],
    device: torch.device,
    pad_token_id: int,
    chunk_tokens: int,
) -> tuple[torch.Tensor, int]:
    """Compute compact KL from a top-k-plus-remainder cache in one forward."""
    input_device = model_input_device(model, device)
    input_ids, attention_mask, teacher_indices, teacher_log_probs, target_mask = _collate_topk_remainder_samples(
        samples,
        input_device,
        pad_token_id,
    )
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    target_length = teacher_indices.shape[1]
    if logits.shape[1] < target_length:
        raise RuntimeError(f"model logits are shorter than cached targets: {logits.shape[1]} < {target_length}")
    token_count = int(target_mask.sum().item())
    if token_count <= 0:
        raise RuntimeError("padded top-k-plus-remainder batch has no supervised tokens")
    valid_logits = logits[:, :target_length][target_mask]
    valid_indices = teacher_indices[target_mask]
    valid_log_probs = teacher_log_probs[target_mask]
    return _chunked_topk_remainder_loss(
        valid_logits,
        valid_indices,
        valid_log_probs,
        chunk_tokens,
    ), token_count


def batch_loss(
    model,
    samples: list[dict[str, object]],
    device: torch.device,
    pad_token_id: int = 0,
    chunk_tokens: int = 64,
) -> tuple[torch.Tensor, dict[str, float]]:
    if len(samples) > 1:
        loss, tokens = batched_topk_remainder_loss(
            model,
            samples,
            device,
            pad_token_id,
            chunk_tokens,
        )
        return loss, {
            "topk_remainder_kl_loss": float(loss.detach().cpu()),
            "tokens": tokens,
        }

    weighted_loss = None
    total_tokens = 0
    per_sample_losses: list[float] = []
    for sample in samples:
        loss, tokens = topk_remainder_loss(model, sample, device, chunk_tokens)
        weighted_loss = loss * tokens if weighted_loss is None else weighted_loss + loss * tokens
        total_tokens += tokens
        per_sample_losses.append(float(loss.detach().cpu()))
    if total_tokens <= 0 or weighted_loss is None:
        raise RuntimeError("empty batch")
    return weighted_loss / total_tokens, {
        "topk_remainder_kl_loss": sum(per_sample_losses) / max(len(per_sample_losses), 1),
        "tokens": total_tokens,
    }


# Backward-compatible function names for downstream code written against v1.
topk_tail_loss = topk_remainder_loss
batched_topk_tail_loss = batched_topk_remainder_loss


@torch.no_grad()
def evaluate(
    model,
    samples: list[dict[str, object]],
    device: torch.device,
    limit: int,
    batch_size: int,
    pad_token_id: int = 0,
    chunk_tokens: int = 64,
) -> float:
    model.eval()
    evaluation_samples = samples[:limit] if limit and limit > 0 else samples
    weighted_loss = 0.0
    total_tokens = 0
    for start in range(0, len(evaluation_samples), batch_size):
        loss, details = batch_loss(
            model,
            evaluation_samples[start : start + batch_size],
            device,
            pad_token_id,
            chunk_tokens,
        )
        tokens = int(details["tokens"])
        weighted_loss += float(loss.detach().cpu()) * tokens
        total_tokens += tokens
    restore_lodiq_train_mode(model)
    return weighted_loss / max(total_tokens, 1)


def supervised_tokens(sample: dict[str, object]) -> int:
    return int(sample.get("supervised_tokens", sample["target_positions"].numel()))


def validate_full_sequence_cache(samples: list[dict[str, object]], split: str) -> None:
    for index, sample in enumerate(samples):
        total_tokens = int(sample["total_tokens"])
        expected_tokens = max(total_tokens - 1, 0)
        target_positions = sample["target_positions"].reshape(-1).cpu()
        if target_positions.numel() != expected_tokens:
            raise RuntimeError(
                f"{split} sample {index} is not full-sequence: "
                f"target_positions={target_positions.numel()}, expected={expected_tokens}"
            )
        if sample.get("supervised_tokens") is not None and int(sample["supervised_tokens"]) != expected_tokens:
            raise RuntimeError(
                f"{split} sample {index} has supervised_tokens={sample['supervised_tokens']}, "
                f"expected={expected_tokens}"
            )
        expected_positions = torch.arange(expected_tokens, dtype=target_positions.dtype)
        if not torch.equal(target_positions, expected_positions):
            raise RuntimeError(f"{split} sample {index} target positions do not cover the full sequence")


def validate_cache_scope(*infos: dict[str, object]) -> None:
    for info in infos:
        loss_scope = info.get("loss_scope")
        if loss_scope is not None and loss_scope != "full_sequence":
            raise RuntimeError(
                f"Unsupported cache loss_scope={loss_scope!r}; rebuild with full-sequence targets"
            )
