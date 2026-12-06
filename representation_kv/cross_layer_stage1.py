"""The existing cross-layer attention-rank rule as a reusable candidate pass."""

from __future__ import annotations

import math

import torch


def attention_rank_percentiles(head_scores: torch.Tensor) -> torch.Tensor:
    """Match attention_percentiles' stable ranking of mean query-head votes.

    SnapKV's unpooled score for each KV head is the mean of its query heads.
    Qwen2.5-3B gives the same number of query heads to both KV heads, so the
    mean of the two rows is the cross-layer method's all-query-head vote.
    """
    if head_scores.ndim != 2 or head_scores.shape[0] != 2:
        raise ValueError("Expected unpooled attention scores [2, prefix]")
    prefix = head_scores.shape[1]
    if prefix == 0:
        return head_scores.new_empty((0,))
    scores = head_scores.mean(dim=0)
    order = torch.argsort(scores, stable=True)
    ranks = torch.empty(prefix, dtype=torch.long, device=scores.device)
    ranks[order] = torch.arange(prefix, device=scores.device)
    return ranks.float() / max(prefix - 1, 1)


def cross_layer_stage1(
    scores_by_layer: list[torch.Tensor], ratio: float = 0.70,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Return shared prefix masks, ranks, and changes for every layer.

    Layer zero stays full and initializes each token's last-kept percentile.
    Later layers keep the largest positive percentile changes, updating the
    reference only for selected tokens, exactly as AttentionRankCache does.
    Recent protected tokens are outside the score prefix and added by cache.
    """
    if not scores_by_layer or not 0 < ratio <= 1:
        raise ValueError("Need scores for at least one layer and a valid ratio")
    prefix = scores_by_layer[0].shape[1]
    reference = None
    masks, percentiles, deltas = [], [], []
    for layer, head_scores in enumerate(scores_by_layer):
        if head_scores.shape != (2, prefix):
            raise ValueError("All layers need two heads and the same prefix length")
        current = attention_rank_percentiles(head_scores)
        if layer == 0:
            selected = torch.ones(prefix, dtype=torch.bool, device=current.device)
            delta = torch.full_like(current, float("nan"))
            reference = current.clone()
        else:
            assert reference is not None
            delta = current - reference
            count = math.ceil(ratio * prefix)
            chosen = torch.argsort(delta, descending=True, stable=True)[:count]
            selected = torch.zeros(prefix, dtype=torch.bool, device=current.device)
            selected[chosen] = True
            reference[chosen] = current[chosen]
        masks.append(selected)
        percentiles.append(current)
        deltas.append(delta)
    return masks, percentiles, deltas
