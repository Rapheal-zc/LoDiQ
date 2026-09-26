from __future__ import annotations

import torch

def activation_amax_permutation(activation_amax: torch.Tensor) -> torch.Tensor:
    """Return the stable ascending channel order used by RC."""
    if activation_amax.dim() != 1:
        raise ValueError(f"activation_amax must be 1D, got shape={tuple(activation_amax.shape)}")
    return torch.argsort(activation_amax.float(), descending=False, stable=True)
