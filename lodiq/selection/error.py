from __future__ import annotations

import torch

from lodiq.quantization import fake_quant_weight

def stable_score_tail_permutation(
    base_permutation: torch.Tensor,
    channel_scores: torch.Tensor,
    tail_size: int,
) -> torch.Tensor:
    """Move the highest-scoring channels to the tail without changing base order."""
    base_permutation = base_permutation.detach().cpu().long()
    channel_scores = channel_scores.detach().cpu().float()
    if base_permutation.dim() != 1:
        raise ValueError("base_permutation must be 1D")
    if channel_scores.shape != base_permutation.shape:
        raise ValueError(
            f"channel_scores shape={tuple(channel_scores.shape)} does not match "
            f"base_permutation shape={tuple(base_permutation.shape)}"
        )
    if not 0 < tail_size <= base_permutation.numel():
        raise ValueError(f"tail_size must be in (0, {base_permutation.numel()}], got {tail_size}")

    selected = torch.zeros(channel_scores.numel(), dtype=torch.bool)
    selected[torch.argsort(channel_scores, descending=True, stable=True)[:tail_size]] = True
    selected_in_base_order = selected[base_permutation]
    return torch.cat(
        (
            base_permutation[~selected_in_base_order],
            base_permutation[selected_in_base_order],
        )
    )


@torch.no_grad()
def quantization_impact_scores(
    weight: torch.Tensor,
    activation_residual_l2: torch.Tensor,
    base_permutation: torch.Tensor,
    *,
    group_size: int,
    quant_format: str = "mxfp4",
) -> torch.Tensor:
    """Estimate each channel's output impact under one aligned quantized layout.

    ``activation_residual_l2`` is indexed by original channel id, while the
    residuals themselves must have been measured after applying
    ``base_permutation``. Weight columns are quantized under that same
    permutation before their energy is mapped back to original channel ids.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got shape={tuple(weight.shape)}")
    in_features = weight.shape[1]
    if activation_residual_l2.shape != (in_features,):
        raise ValueError(
            f"activation_residual_l2 must have shape ({in_features},), "
            f"got {tuple(activation_residual_l2.shape)}"
        )
    if base_permutation.shape != (in_features,):
        raise ValueError(
            f"base_permutation must have shape ({in_features},), got {tuple(base_permutation.shape)}"
        )

    permutation = base_permutation.to(device=weight.device, dtype=torch.long)
    weight_permuted = weight.detach().index_select(1, permutation)
    quantized_weight_permuted = fake_quant_weight(
        weight_permuted,
        quant_format=quant_format,
        group_size=group_size,
        out_dtype=torch.float32,
        ste=False,
    )
    weight_l2_permuted = quantized_weight_permuted.float().square().sum(0).cpu()
    weight_l2 = torch.empty(in_features, dtype=torch.float32)
    weight_l2[base_permutation.detach().cpu().long()] = weight_l2_permuted
    return activation_residual_l2.detach().cpu().float() * weight_l2
