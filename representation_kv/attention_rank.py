"""Prefill-only cross-layer retention using SnapKV-style attention votes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cache import LayerKV, RetainedCache


def attention_percentiles(
    query: torch.Tensor, key: torch.Tensor, window: int, kernel: int,
    scale: float, groups: int,
) -> torch.Tensor:
    """Rank observation-window votes over prefix positions.

    Query heads sharing a KV head vote separately; their votes are averaged,
    yielding one token score for the shared-token cache policy. Optional
    pooling is available for an ablation when ``kernel`` is greater than one.
    Ties are resolved by original position for reproducibility.
    """
    length = key.shape[2]
    observed = min(window, length)
    prefix = length - observed
    if prefix == 0:
        return torch.empty(0, device=key.device, dtype=torch.float32)

    # Only W query rows are materialized. All keys enter each row's softmax;
    # causal masking prevents an observation query seeing a future window key.
    repeated_key = key.repeat_interleave(groups, dim=1)
    logits = torch.matmul(query[:, :, -observed:].float(),
                          repeated_key.float().transpose(-2, -1))
    logits.mul_(scale)
    query_positions = torch.arange(prefix, length, device=key.device)
    key_positions = torch.arange(length, device=key.device)
    logits.masked_fill_(key_positions[None, :] > query_positions[:, None],
                        torch.finfo(logits.dtype).min)
    votes = torch.softmax(logits, dim=-1)[..., :prefix].sum(dim=-2)
    if kernel > 1:
        votes = F.max_pool1d(votes, kernel_size=kernel, stride=1,
                             padding=kernel // 2)
    scores = votes.mean(dim=1)[0]
    order = torch.argsort(scores, stable=True)
    ranks = torch.empty(prefix, device=key.device, dtype=torch.long)
    ranks[order] = torch.arange(prefix, device=key.device)
    return ranks.float() / max(prefix - 1, 1)


class AttentionRankCache(RetainedCache):
    """Top-K prefix by percentile change from each token's last kept layer."""

    def __init__(self, layers: int, ratio: float, window: int = 32,
                 kernel: int = 1, layer_counts: list[int] | None = None):
        super().__init__(layers, ratio)
        if window < 1 or kernel < 1 or kernel % 2 != 1:
            raise ValueError("window must be positive and kernel must be positive odd")
        self.window = window
        self.kernel = kernel
        if layer_counts is not None and (len(layer_counts) != layers or
                                          any(count < 0 for count in layer_counts)):
            raise ValueError("Expected one nonnegative budget per layer")
        self.layer_counts = layer_counts
        self.reference_percentile: torch.Tensor | None = None
        self.percentile_trace: list[torch.Tensor] = []
        self.delta_trace: list[torch.Tensor] = []

    def start_prefill(self, token_count: int) -> None:
        super().start_prefill(token_count)
        self.reference_percentile = None
        self.percentile_trace = []
        self.delta_trace = []

    def finish_token_pass(self) -> None:
        self.reference_percentile = None
        self.reference_layer = None

    def store_prefill(
        self, layer: int, query: torch.Tensor, key: torch.Tensor,
        value: torch.Tensor, scale: float, groups: int,
    ) -> None:
        percentiles = attention_percentiles(
            query, key, self.window, self.kernel, scale, groups)
        self.store_prefill_percentiles(layer, percentiles, key, value)

    def store_prefill_percentiles(
        self, layer: int, percentiles: torch.Tensor,
        key: torch.Tensor, value: torch.Tensor,
    ) -> None:
        """Build this layer's cache from scores shared across ratio conditions."""
        length = key.shape[2]
        prefix = max(length - self.window, 0)
        if percentiles.shape != (prefix,):
            raise ValueError("One percentile is required per historical token")
        if layer == 0:
            self.reference_percentile = percentiles.clone()
            self.reference_layer = torch.zeros(
                prefix, dtype=torch.int16, device=key.device)
            delta = torch.full((prefix,), float("nan"), device=key.device)
            prior = torch.full((length,), -1, dtype=torch.int16, device=key.device)
            indices = torch.arange(length, device=key.device)
        else:
            assert self.reference_percentile is not None
            assert self.reference_layer is not None
            delta = percentiles - self.reference_percentile
            prior = torch.full((length,), -1, dtype=torch.int16, device=key.device)
            prior[:prefix] = self.reference_layer
            count = (self.layer_counts[layer] if self.layer_counts is not None
                     else math.ceil(self.ratio * prefix))
            if count > prefix:
                raise ValueError("Layer budget exceeds historical prefix")
            # Stable sorting makes equal deltas choose the earlier position.
            selected_prefix = torch.argsort(delta, descending=True,
                                            stable=True)[:count].sort().values
            tail = torch.arange(prefix, length, device=key.device)
            indices = torch.cat((selected_prefix, tail))
            self.reference_percentile[selected_prefix] = percentiles[selected_prefix]
            self.reference_layer[selected_prefix] = layer

        selected = torch.zeros(length, dtype=torch.bool, device=key.device)
        selected[indices] = True
        percentile_row = torch.full((length,), float("nan"), device=key.device)
        delta_row = percentile_row.clone()
        percentile_row[:prefix] = percentiles
        delta_row[:prefix] = delta
        self.percentile_trace.append(percentile_row.cpu())
        self.delta_trace.append(delta_row.cpu())
        self.prefill_selected.append(selected.cpu())
        self.prefill_reference_layers.append(prior.cpu())
        # A complete, chronological selection can alias the shared prefill
        # tensors: decode replaces (rather than mutates) the cache tensors.
        full_selection = indices.numel() == length
        self.layers[layer] = LayerKV(
            key if full_selection else key.index_select(2, indices).contiguous(),
            value if full_selection else value.index_select(2, indices).contiguous(),
            indices.to(torch.long),
            torch.empty(0, device=key.device),
        )

    def store_decode(
        self, layer: int, position: int, hidden: torch.Tensor,
        key: torch.Tensor, value: torch.Tensor,
    ) -> bool:
        entry = self.layers[layer]
        assert entry is not None
        entry.keys = torch.cat((entry.keys, key), dim=2)
        entry.values = torch.cat((entry.values, value), dim=2)
        entry.positions = torch.cat((entry.positions, torch.tensor(
            [position], dtype=torch.long, device=key.device)))
        self.decode_scores[layer].append(torch.tensor(float("nan")))
        self.decode_selected[layer].append(True)
        self.decode_reference_layers[layer].append(-1)
        self.decode_evicted_positions[layer].append(-1)
        return True

    def save_trace(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        layers = len(self.layers)
        decoded = len(self.decode_selected[0])
        if any(len(row) != decoded for row in self.decode_selected):
            raise RuntimeError("Incomplete decode trace")
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                prefill_percentile=torch.stack(self.percentile_trace).numpy(),
                prefill_delta=torch.stack(self.delta_trace).numpy(),
                prefill_selected=torch.stack(self.prefill_selected).numpy(),
                prefill_reference_layer=torch.stack(
                    self.prefill_reference_layers).numpy(),
                decode_selected=np.asarray(self.decode_selected, dtype=np.bool_),
                decode_positions=np.arange(self.prompt_tokens,
                                           self.prompt_tokens + decoded),
                observation_window=self.window,
                pooling_kernel=self.kernel,
            )
        temporary.replace(path)
