"""Deprecated aliases for the compact top-k-plus-remainder KL API.

New code should import from :mod:`lodiq.training.compact_kl`.  These aliases
remain available so existing integrations and caches continue to work.
"""

from lodiq.training.compact_kl import (
    build_topk_remainder_targets as build_topk_tail_targets,
    topk_remainder_kl_loss as topk_tail_kl_loss,
    topk_remainder_log_distribution as topk_tail_log_distribution,
)

__all__ = [
    "build_topk_tail_targets",
    "topk_tail_kl_loss",
    "topk_tail_log_distribution",
]
