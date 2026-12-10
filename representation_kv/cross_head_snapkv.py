"""Two-stage, position-aligned cross-head selection using SnapKV votes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from .cache import RetainedCache
from .snapkv import snapkv_scores


def score_percentiles(scores: torch.Tensor) -> torch.Tensor:
    """Per-head midranks, so tied attention scores receive the same rank."""
    heads, length = scores.shape
    if length == 0:
        return scores.clone()
    ranks = torch.empty_like(scores)
    for head in range(heads):
        ordered = scores[head].sort().values.contiguous()
        left = torch.searchsorted(ordered, scores[head].contiguous(), right=False)
        right = torch.searchsorted(ordered, scores[head].contiguous(), right=True)
        ranks[head] = (left + right - 1).float() / (2 * max(length - 1, 1))
    return ranks


def select_global_raw_topk(scores: torch.Tensor, ratio: float) -> torch.Tensor:
    """Select the highest raw head-position scores under one layer budget."""
    if scores.ndim != 2 or scores.shape[0] < 1 or not 0 < ratio <= 1:
        raise ValueError("Expected [heads, positions] scores and a ratio in (0, 1]")
    heads, length = scores.shape
    budget = heads * math.ceil(ratio * length)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    if budget:
        order = torch.argsort(scores.flatten(), descending=True, stable=True)
        selected.view(-1)[order[:budget]] = True
    return selected


def select_progressive_cross_head(
    scores: torch.Tensor, ratio: float, normalization: str = "percentile",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill each head's budget by cross-head rank, then per-head percentile.

    Percentiles rank positions within each head. At each position, equal
    percentiles are ordered by raw score, then by original head index.
    The total floor budget is split evenly across heads, with remaining slots
    assigned by head index. Returns selection, percentiles, and zero-based rank.
    """
    if scores.ndim != 2 or scores.shape[0] < 1 or not 0 < ratio <= 1:
        raise ValueError("Expected [heads, positions] scores and ratio in (0, 1]")
    if normalization != "percentile":
        raise ValueError(f"Unsupported cross-head normalization: {normalization}")
    if not torch.isfinite(scores).all():
        raise ValueError("Attention scores must be finite")
    heads, width = scores.shape
    percentiles = score_percentiles(scores)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    ranks = torch.empty_like(scores, dtype=torch.long)
    if width == 0:
        return selected, percentiles, ranks

    # Stable sorts preserve the earlier raw-score order when percentiles tie.
    raw_order = torch.argsort(scores, dim=0, descending=True, stable=True)
    normalized_in_raw_order = percentiles.gather(0, raw_order)
    order = raw_order.gather(0, torch.argsort(
        normalized_in_raw_order, dim=0, descending=True, stable=True))
    ranks.scatter_(0, order, torch.arange(heads, device=scores.device)[:, None]
                   .expand(heads, width))

    total = math.floor(ratio * heads * width)
    base, extra = divmod(total, heads)
    for head in range(heads):
        quota = base + (head < extra)
        # A stable second sort keeps descending percentile order within each
        # rank category. Equal percentiles favor earlier token positions.
        by_percentile = torch.argsort(percentiles[head], descending=True, stable=True)
        by_rank = torch.argsort(ranks[head, by_percentile], stable=True)
        selected[head, by_percentile[by_rank[:quota]]] = True
    assert int(selected.sum()) == total
    return selected, percentiles, ranks


def select_progressive_cross_head_neighborhood(
    scores: torch.Tensor, ratio: float, neighborhood_width: int = 5,
    normalization: str = "percentile",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand per-head rank-selected centers, then prune by propagated percentile.

    Each center contributes its own percentile to same-head neighbors. Overlaps
    take the maximum. The final per-head quota equals that head's center count.
    Equal propagated scores favor centers, then earlier positions.
    """
    if neighborhood_width not in (3, 5):
        raise ValueError("Neighborhood width must be 3 or 5")
    centers, percentiles, ranks = select_progressive_cross_head(
        scores, ratio, normalization)
    heads, width = scores.shape
    propagated = torch.full_like(percentiles, -float("inf"))
    radius = neighborhood_width // 2
    for offset in range(-radius, radius + 1):
        if offset < 0:
            source = slice(-offset, width)
            target = slice(0, width + offset)
        else:
            source = slice(0, width - offset)
            target = slice(offset, width)
        contribution = torch.where(
            centers[:, source], percentiles[:, source], -float("inf"))
        propagated[:, target] = torch.maximum(propagated[:, target], contribution)

    expanded = torch.isfinite(propagated)
    selected = torch.zeros_like(centers)
    for head in range(heads):
        quota = int(centers[head].sum())
        # Stable score sort preserves the earlier center-first, position-order
        # sort when propagated percentiles tie.
        center_first = torch.argsort(centers[head].to(torch.int8),
                                      descending=True, stable=True)
        by_score = torch.argsort(propagated[head, center_first],
                                 descending=True, stable=True)
        selected[head, center_first[by_score[:quota]]] = True
    assert not torch.any(selected & ~expanded)
    assert torch.equal(selected.sum(dim=1), centers.sum(dim=1))
    return selected, centers, percentiles, ranks, propagated


def select_cross_head(
    scores: torch.Tensor, ratio: float, *, low: float = 0.30,
    high: float = 0.70, closeness: float = 0.15,
    candidate_multiplier: float = 1.20,
    final_budget_per_head: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Stage 1 candidates, final per-head mask, and percentiles.

    The total final head-token budget equals independent SnapKV. Stage 1
    compares both heads at each original position, then retains an oversized
    candidate pool. Stage 2 applies per-head Top-K only within that pool.
    """
    if scores.ndim != 2 or scores.shape[0] != 2:
        raise ValueError("Cross-head selection requires scores [2, positions]")
    if not 0 < ratio <= 1 or not 0 <= low < high <= 1:
        raise ValueError("Invalid retention ratio or percentile bands")
    if closeness < 0 or candidate_multiplier < 1:
        raise ValueError("Closeness must be nonnegative and candidates >= budget")
    heads, length = scores.shape
    percentiles = score_percentiles(scores)
    if length == 0 or ratio == 1:
        full = torch.ones_like(scores, dtype=torch.bool)
        return full, full.clone(), percentiles

    gap = (percentiles[0] - percentiles[1]).abs()
    eligible = percentiles >= low
    different = gap > closeness
    winner = percentiles.argmax(dim=0)
    eligible[:, different] = False
    columns = torch.nonzero(different & (percentiles.max(dim=0).values >= low),
                            as_tuple=False).flatten()
    eligible[winner[columns], columns] = True

    per_head_budget = (math.ceil(ratio * length) if final_budget_per_head is None
                       else final_budget_per_head)
    if not 0 <= per_head_budget <= length:
        raise ValueError("Final budget exceeds the available candidate positions")
    final_budget = heads * per_head_budget
    candidate_budget = min(heads * length,
                           max(final_budget, math.ceil(candidate_multiplier * final_budget)))
    # Give both-high, close pairs first access to the candidate pool. Medium
    # pairs remain provisional and compete on their original attention scores.
    flat_scores = scores.flatten()
    order = torch.argsort(flat_scores, descending=True, stable=True)
    eligible_flat = eligible.flatten()
    strong_pair = ((percentiles >= high).all(dim=0) & ~different)
    strong_flat = strong_pair.repeat(heads)
    priority = torch.cat((order[eligible_flat[order] & strong_flat[order]],
                          order[eligible_flat[order] & ~strong_flat[order]]))
    chosen = priority[:candidate_budget]
    if chosen.numel() < candidate_budget:
        rejected = order[~eligible_flat[order]]
        chosen = torch.cat((chosen, rejected[:candidate_budget - chosen.numel()]))
    candidates = torch.zeros_like(eligible_flat)
    candidates[chosen] = True
    candidates = candidates.view_as(scores)
    if candidate_multiplier == 1.0:
        # Direct cross-head selection fills the final budget, with no
        # subsequent within-head Top-K pass. An optional cross-layer mask
        # may already have restricted the input positions.
        assert int(candidates.sum()) == final_budget
        return candidates, candidates.clone(), percentiles

    # Allocate the same total slots as SnapKV, allowing the two head quotas
    # to differ in proportion to the Stage 1 candidate counts.
    counts = candidates.sum(dim=1)
    first = round(final_budget * int(counts[0]) / int(counts.sum()))
    first = min(int(counts[0]), max(final_budget - int(counts[1]), first))
    quotas = (first, final_budget - first)
    selected = torch.zeros_like(candidates)
    for head, quota in enumerate(quotas):
        positions = torch.nonzero(candidates[head], as_tuple=False).flatten()
        ranked = torch.argsort(scores[head, positions], descending=True, stable=True)
        selected[head, positions[ranked[:quota]]] = True
    assert int(selected.sum()) == final_budget
    return candidates, selected, percentiles


@dataclass
class HeadLayerKV:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    positions: list[torch.Tensor]


class CrossHeadSnapKVCache(RetainedCache):
    """Compact K/V lists permit different historical lengths per KV head."""

    def __init__(self, layers: int, ratio: float, window: int = 32,
                 low: float = 0.30, high: float = 0.70,
                 closeness: float = 0.15, candidate_multiplier: float = 1.20,
                 layer_historical_counts: list[int] | None = None,
                 selection_rule: str = "percentile",
                 normalization: str = "percentile",
                 neighborhood_width: int = 5):
        super().__init__(layers, ratio)
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.low = low
        self.high = high
        self.closeness = closeness
        self.candidate_multiplier = candidate_multiplier
        if selection_rule not in ("percentile", "global_raw_topk", "random_global_topk",
                                  "progressive_cross_head",
                                  "progressive_cross_head_neighborhood"):
            raise ValueError("Unknown cross-head selection rule")
        self.selection_rule = selection_rule
        if normalization != "percentile":
            raise ValueError(f"Unsupported cross-head normalization: {normalization}")
        self.normalization = normalization
        if neighborhood_width not in (3, 5):
            raise ValueError("Neighborhood width must be 3 or 5")
        self.neighborhood_width = neighborhood_width
        if layer_historical_counts is not None and (
                len(layer_historical_counts) != layers or
                any(count < 0 for count in layer_historical_counts)):
            raise ValueError("Expected one nonnegative historical budget per layer")
        self.layer_historical_counts = layer_historical_counts
        self.candidate_trace: list[torch.Tensor] = []
        self.cross_layer_trace: list[torch.Tensor] = []
        self.score_trace: list[torch.Tensor] = []
        self.percentile_trace: list[torch.Tensor] = []
        self.rank_trace: list[torch.Tensor] = []
        self.center_trace: list[torch.Tensor] = []
        self.expanded_trace: list[torch.Tensor] = []
        self.propagated_trace: list[torch.Tensor] = []

    def start_prefill(self, token_count: int) -> None:
        super().start_prefill(token_count)
        self.candidate_trace = []
        self.cross_layer_trace = []
        self.score_trace = []
        self.percentile_trace = []
        self.rank_trace = []
        self.center_trace = []
        self.expanded_trace = []
        self.propagated_trace = []

    def store_prefill(self, layer: int, query: torch.Tensor, key: torch.Tensor,
                      value: torch.Tensor, scale: float, groups: int) -> None:
        scores = snapkv_scores(query, key, self.window, 1, scale, groups)
        self.store_prefill_scores(layer, scores, key, value)

    def store_prefill_scores(self, layer: int, scores: torch.Tensor,
                             key: torch.Tensor, value: torch.Tensor,
                             stage1_mask: torch.Tensor | None = None) -> None:
        length = key.shape[2]
        heads = key.shape[1]
        if heads != 2 and self.selection_rule not in (
                "progressive_cross_head", "progressive_cross_head_neighborhood"):
            raise ValueError("This experiment requires exactly two KV heads")
        if self.selection_rule in ("global_raw_topk", "random_global_topk",
                                   "progressive_cross_head",
                                   "progressive_cross_head_neighborhood"):
            observed = min(self.window, length)
            prefix = length - observed
            if scores.shape != (heads, prefix) or stage1_mask is not None:
                raise ValueError("This selection rule requires all historical scores")
            if self.selection_rule == "progressive_cross_head_neighborhood":
                selected_prefix, centers, normalized, ranks, propagated = (
                    select_progressive_cross_head_neighborhood(
                        scores, self.ratio, self.neighborhood_width,
                        self.normalization))
                expanded = torch.isfinite(propagated)
                self.center_trace.append(torch.cat((centers, torch.zeros(
                    (heads, observed), dtype=torch.bool, device=key.device)), dim=1).cpu())
                self.expanded_trace.append(torch.cat((expanded, torch.zeros(
                    (heads, observed), dtype=torch.bool, device=key.device)), dim=1).cpu())
                self.propagated_trace.append(torch.cat((propagated, torch.full(
                    (heads, observed), float("nan"), device=key.device)), dim=1).cpu())
            elif self.selection_rule == "progressive_cross_head":
                selected_prefix, normalized, ranks = select_progressive_cross_head(
                    scores, self.ratio, self.normalization)
            else:
                selected_prefix = select_global_raw_topk(scores, self.ratio)
                normalized = torch.full_like(scores, float("nan"))
                ranks = torch.full_like(scores, -1, dtype=torch.long)
            selected = torch.cat((selected_prefix, torch.ones(
                (heads, observed), dtype=torch.bool, device=key.device)), dim=1)
            self.cross_layer_trace.append(torch.ones(length, dtype=torch.bool).cpu())
            if self.selection_rule == "progressive_cross_head_neighborhood":
                candidates = torch.cat((expanded, torch.ones(
                    (heads, observed), dtype=torch.bool, device=key.device)), dim=1)
            else:
                candidates = selected
            self.candidate_trace.append(candidates.cpu())
            self.prefill_selected.append(selected.cpu())
            full_scores = torch.cat((scores, torch.full(
                (heads, observed), float("nan"), device=key.device)), dim=1)
            self.score_trace.append(full_scores.cpu())
            self.percentile_trace.append(torch.cat((normalized, torch.full(
                (heads, observed), float("nan"), device=key.device)), dim=1).cpu())
            self.rank_trace.append(torch.cat((ranks, torch.full(
                (heads, observed), -1, dtype=torch.long, device=key.device)), dim=1).cpu())
            positions = [torch.nonzero(selected[h], as_tuple=False).flatten()
                         for h in range(heads)]
            self.layers[layer] = HeadLayerKV(
                [key[:, h:h + 1].index_select(2, positions[h]).contiguous()
                 for h in range(heads)],
                [value[:, h:h + 1].index_select(2, positions[h]).contiguous()
                 for h in range(heads)],
                positions,
            )
            return
        observed = min(self.window, length)
        prefix = length - observed
        if scores.shape != (heads, prefix):
            raise ValueError("Expected one prefill score per head and prefix token")
        if stage1_mask is None or self.ratio == 1.0:
            stage1_mask = torch.ones(prefix, dtype=torch.bool, device=key.device)
        if stage1_mask.shape != (prefix,) or stage1_mask.dtype != torch.bool:
            raise ValueError("Expected one shared Stage 1 mask per prefix token")
        allowed = torch.nonzero(stage1_mask, as_tuple=False).flatten()
        candidates_small, selected_small, percentiles_small = select_cross_head(
            scores.index_select(1, allowed), self.ratio,
            final_budget_per_head=(self.layer_historical_counts[layer]
                                   if self.layer_historical_counts is not None
                                   else math.ceil(self.ratio * prefix)),
            low=self.low, high=self.high,
            closeness=self.closeness,
            candidate_multiplier=self.candidate_multiplier,
        )
        candidates = torch.zeros((heads, prefix), dtype=torch.bool, device=key.device)
        selected = torch.zeros_like(candidates)
        percentiles = torch.full((heads, prefix), float("nan"), device=key.device)
        candidates[:, allowed] = candidates_small
        selected[:, allowed] = selected_small
        percentiles[:, allowed] = percentiles_small
        tail = torch.ones((heads, observed), dtype=torch.bool, device=key.device)
        self.cross_layer_trace.append(torch.cat((stage1_mask, tail[0])).cpu())
        candidate_full = torch.cat((candidates, tail), dim=1)
        selected_full = torch.cat((selected, tail), dim=1)
        self.candidate_trace.append(candidate_full.cpu())
        self.prefill_selected.append(selected_full.cpu())
        self.score_trace.append(torch.cat((scores, torch.full(
            (heads, observed), float("nan"), device=key.device)), dim=1).cpu())
        self.percentile_trace.append(torch.cat((percentiles, torch.full(
            (heads, observed), float("nan"), device=key.device)), dim=1).cpu())
        self.rank_trace.append(torch.full((heads, length), -1, dtype=torch.long).cpu())
        positions = [torch.nonzero(selected_full[h], as_tuple=False).flatten()
                     for h in range(heads)]
        self.layers[layer] = HeadLayerKV(
            [key[:, h:h + 1].index_select(2, positions[h]).contiguous()
             for h in range(heads)],
            [value[:, h:h + 1].index_select(2, positions[h]).contiguous()
             for h in range(heads)],
            positions,
        )

    def store_decode(self, layer: int, position: int, key: torch.Tensor,
                     value: torch.Tensor) -> bool:
        entry = self.layers[layer]
        assert entry is not None
        for head in range(len(entry.keys)):
            entry.keys[head] = torch.cat((entry.keys[head], key[:, head:head + 1]), dim=2)
            entry.values[head] = torch.cat((entry.values[head], value[:, head:head + 1]), dim=2)
            entry.positions[head] = torch.cat((entry.positions[head], torch.tensor(
                [position], dtype=torch.long, device=key.device)))
        self.decode_selected[layer].append(True)
        return True

    def head_counts(self) -> list[list[int]]:
        return [[item.shape[2] for item in entry.keys] if entry is not None else []
                for entry in self.layers]

    def counts(self) -> list[float]:
        return [sum(row) / len(row) if row else 0 for row in self.head_counts()]

    def kv_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for entry in self.layers
                   if entry is not None for t in (*entry.keys, *entry.values))

    def metadata_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for entry in self.layers
                   if entry is not None for t in entry.positions)

    def save_trace(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        neighborhood_trace = {}
        if self.selection_rule == "progressive_cross_head_neighborhood":
            neighborhood_trace = {
                "prefill_centers": torch.stack(self.center_trace).numpy(),
                "prefill_expanded": torch.stack(self.expanded_trace).numpy(),
                "prefill_propagated_percentile": torch.stack(
                    self.propagated_trace).numpy(),
                "neighborhood_width": self.neighborhood_width,
            }
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                prefill_scores=torch.stack(self.score_trace).numpy(),
                prefill_percentiles=torch.stack(self.percentile_trace).numpy(),
                prefill_cross_head_rank=torch.stack(self.rank_trace).numpy(),
                stage1_candidates=torch.stack(self.candidate_trace).numpy(),
                cross_layer_stage1=torch.stack(self.cross_layer_trace).numpy(),
                prefill_selected=torch.stack(self.prefill_selected).numpy(),
                decode_selected=np.asarray(self.decode_selected, dtype=np.bool_),
                decode_positions=np.arange(self.prompt_tokens,
                                           self.prompt_tokens + len(self.decode_selected[0])),
                observation_window=self.window,
                pooling_kernel=1,
                selection_scope=("global_raw_head_token_topk" if self.selection_rule == "global_raw_topk"
                                 else "global_random_head_token_topk"
                                 if self.selection_rule == "random_global_topk"
                                 else "per_head_progressive_cross_head_rank"
                                 if self.selection_rule == "progressive_cross_head"
                                 else "per_head_progressive_cross_head_neighborhood"
                                 if self.selection_rule == "progressive_cross_head_neighborhood"
                                 else "position_aligned_cross_head_then_per_head"),
                normalization=(self.normalization if self.selection_rule in (
                    "progressive_cross_head", "progressive_cross_head_neighborhood")
                               else "none"),
                low_percentile=self.low,
                high_percentile=self.high,
                closeness=self.closeness,
                candidate_multiplier=self.candidate_multiplier,
                **neighborhood_trace,
            )
        temporary.replace(path)
