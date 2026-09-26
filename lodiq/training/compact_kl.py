"""Compact top-k-plus-remainder targets for LoDiQ distillation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def topk_remainder_log_distribution(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Return top-k log probabilities followed by the vocabulary-remainder bin.

    The selected entries retain their unconditional vocabulary probabilities.
    The final entry aggregates the probability of every token not selected by
    ``topk_indices``.  Keeping this remainder bin preserves normalization over
    the full vocabulary instead of renormalizing only the selected tokens.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [tokens, vocab], got {tuple(logits.shape)}")
    if topk_indices.ndim != 2 or topk_indices.shape[0] != logits.shape[0]:
        raise ValueError(
            "topk_indices must have shape [tokens, top_k] with the same token count as logits"
        )
    vocab_size = logits.shape[-1]
    top_k = topk_indices.shape[-1]
    if not 0 < top_k < vocab_size:
        raise ValueError(f"top_k must be in [1, {vocab_size - 1}], got {top_k}")

    full_logits = logits.float()
    indices = topk_indices.to(device=full_logits.device, dtype=torch.long, non_blocking=True)
    if indices.numel() and (indices.min() < 0 or indices.max() >= vocab_size):
        raise ValueError("topk_indices contain an out-of-range vocabulary index")

    log_normalizer = torch.logsumexp(full_logits, dim=-1, keepdim=True)
    selected_log_probs = full_logits.gather(-1, indices) - log_normalizer
    remainder_logits = full_logits.clone()
    remainder_logits.scatter_(-1, indices, -torch.inf)
    remainder_log_prob = (
        torch.logsumexp(remainder_logits, dim=-1, keepdim=True) - log_normalizer
    )
    return torch.cat((selected_log_probs, remainder_log_prob), dim=-1)


def build_topk_remainder_targets(
    logits: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k tokens and build the compact top-k-plus-remainder target."""
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [tokens, vocab], got {tuple(logits.shape)}")
    if not 0 < top_k < logits.shape[-1]:
        raise ValueError(f"top_k must be in [1, {logits.shape[-1] - 1}], got {top_k}")
    topk_indices = torch.topk(logits.float(), top_k, dim=-1).indices
    return topk_indices, topk_remainder_log_distribution(logits, topk_indices)


def topk_remainder_kl_loss(
    student_logits: torch.Tensor,
    teacher_indices: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute KL(teacher || student) on the top-k-plus-remainder partition."""
    if teacher_log_probs.ndim != 2:
        raise ValueError("teacher_log_probs must have shape [tokens, top_k + 1]")
    if teacher_indices.ndim != 2:
        raise ValueError("teacher_indices must have shape [tokens, top_k]")
    if (
        teacher_log_probs.shape[0] != student_logits.shape[0]
        or teacher_indices.shape[0] != student_logits.shape[0]
    ):
        raise ValueError("student and teacher token counts differ")
    if teacher_log_probs.shape[-1] != teacher_indices.shape[-1] + 1:
        raise ValueError(
            "teacher_log_probs must contain one remainder bin after the top-k entries"
        )
    student_log_probs = topk_remainder_log_distribution(
        student_logits,
        teacher_indices,
    )
    target = teacher_log_probs.to(
        device=student_log_probs.device,
        dtype=torch.float32,
        non_blocking=True,
    )
    return F.kl_div(
        student_log_probs,
        target,
        reduction="batchmean",
        log_target=True,
    )


__all__ = [
    "build_topk_remainder_targets",
    "topk_remainder_kl_loss",
    "topk_remainder_log_distribution",
]
