"""Per-KV-head similarity-aware width-five SnapKV max pooling."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def max_pool_with_anchors(scores: torch.Tensor, width: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Max-pool [KV heads, prefix positions], returning source positions."""
    if scores.ndim != 2 or width < 1 or width % 2 != 1:
        raise ValueError("Expected [KV heads, positions] and a positive odd width")
    if scores.shape[1] == 0:
        return scores.clone(), torch.empty_like(scores, dtype=torch.long)
    pooled, anchors = F.max_pool1d(
        scores.unsqueeze(0), kernel_size=width, stride=1,
        padding=width // 2, return_indices=True)
    return pooled[0], anchors[0]


def similarity_aware_max_pool(
    scores: torch.Tensor, values: torch.Tensor, threshold: float,
    width: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Suppress positions similar to their own window's max-score anchor.

    `values` contains unrotated V vectors [1, KV heads, full prompt, dim].
    The returned mask marks suppressed historical positions. No operation
    compares a target against neighbors other than its own window anchor.
    """
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Cosine threshold must be within [-1, 1]")
    if values.ndim != 4 or values.shape[0] != 1 or values.shape[1] != scores.shape[0] \
            or values.shape[2] < scores.shape[1]:
        raise ValueError("Values must have shape [1, KV heads, prompt, dim]")
    pooled, anchors = max_pool_with_anchors(scores, width)
    prefix = scores.shape[1]
    if prefix == 0:
        return pooled, anchors, torch.zeros_like(scores, dtype=torch.bool)
    current = values[0, :, :prefix].float()
    anchor_values = current.gather(
        1, anchors[..., None].expand(-1, -1, current.shape[-1]))
    similarity = F.cosine_similarity(current, anchor_values, dim=-1, eps=1e-8)
    positions = torch.arange(prefix, device=scores.device)[None, :]
    excluded = (anchors != positions) & (similarity >= threshold)
    return pooled.masked_fill(excluded, -torch.inf), anchors, excluded
