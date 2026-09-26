"""Offline outlier-channel and rc-linear selection."""

from .outliers import activation_amax_permutation
from .error import quantization_impact_scores, stable_score_tail_permutation

__all__ = ["activation_amax_permutation", "quantization_impact_scores", "stable_score_tail_permutation"]
