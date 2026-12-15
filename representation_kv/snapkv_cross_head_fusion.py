"""Fuse max-pooled SnapKV and relative cross-head token importance."""

from __future__ import annotations

import torch

from .cross_head_snapkv import score_percentiles
from .similarity_snapkv import max_pool_with_anchors


def fused_snapkv_scores(
    raw_scores: torch.Tensor, width: int = 5, alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return fused score, pooled percentile, raw percentile, relative score.

    Percentiles use within-head midranks. At each historical position, the
    relative score compares the current head's raw percentile with the mean
    raw percentile of the other KV heads. A stable per-head Top-K consumes the
    fused scores; the protected observation window is outside this function.
    """
    if raw_scores.ndim != 2 or raw_scores.shape[0] < 2:
        raise ValueError("Expected scores [at least two KV heads, historical positions]")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not torch.isfinite(raw_scores).all():
        raise ValueError("Attention scores must be finite")
    pooled, _ = max_pool_with_anchors(raw_scores, width)
    pooled_percentile = score_percentiles(pooled)
    raw_percentile = score_percentiles(raw_scores)
    other_mean = (raw_percentile.sum(dim=0, keepdim=True) - raw_percentile) / (
        raw_scores.shape[0] - 1)
    relative = (1.0 + raw_percentile - other_mean) / 2.0
    fused = (1.0 - alpha) * pooled_percentile + alpha * relative
    return fused, pooled_percentile, raw_percentile, relative


def rank_weighted_snapkv_scores(
    raw_scores: torch.Tensor, width: int = 5, alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse pooled percentile with raw percentile weighted by cross-head rank.

    Ranks are one-based at each position. Equal raw percentiles favor higher
    raw attention, then the lower head index. The last rank retains weight
    1/H, rather than receiving a zero score.
    """
    if raw_scores.ndim != 2 or raw_scores.shape[0] < 1:
        raise ValueError("Expected scores [KV heads, historical positions]")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not torch.isfinite(raw_scores).all():
        raise ValueError("Attention scores must be finite")
    heads, width_tokens = raw_scores.shape
    pooled, _ = max_pool_with_anchors(raw_scores, width)
    pooled_percentile = score_percentiles(pooled)
    raw_percentile = score_percentiles(raw_scores)
    raw_order = torch.argsort(raw_scores, dim=0, descending=True, stable=True)
    ordered_percentiles = raw_percentile.gather(0, raw_order)
    order = raw_order.gather(0, torch.argsort(
        ordered_percentiles, dim=0, descending=True, stable=True))
    ranks = torch.empty((heads, width_tokens), device=raw_scores.device,
                        dtype=torch.long)
    ranks.scatter_(0, order, torch.arange(1, heads + 1, device=raw_scores.device)
                   [:, None].expand(heads, width_tokens))
    cross_head = raw_percentile * (heads - ranks + 1).to(raw_percentile.dtype) / heads
    fused = (1.0 - alpha) * pooled_percentile + alpha * cross_head
    return fused, pooled_percentile, raw_percentile, cross_head, ranks
