"""Prefill-only SnapKV selection for the repository's Qwen GQA cache."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cache import LayerKV, RetainedCache


def snapkv_scores(query: torch.Tensor, key: torch.Tensor, window: int,
                  kernel: int, scale: float, groups: int) -> torch.Tensor:
    """Return pooled observation votes, one row per KV head.

    Each query head votes using its own causal attention distribution. Query
    heads sharing a KV head are averaged before selecting that head's K/V.
    """
    length = key.shape[2]
    observed = min(window, length)
    prefix = length - observed
    kv_heads = key.shape[1]
    if query.shape[1] != kv_heads * groups:
        raise ValueError("Query/KV head grouping does not match GQA configuration")
    if prefix == 0:
        return torch.empty((kv_heads, 0), device=key.device, dtype=torch.float32)

    repeated_key = key.repeat_interleave(groups, dim=1)
    logits = torch.matmul(query[:, :, -observed:].float(),
                          repeated_key.float().transpose(-2, -1))
    logits.mul_(scale)
    query_positions = torch.arange(prefix, length, device=key.device)
    key_positions = torch.arange(length, device=key.device)
    logits.masked_fill_(key_positions[None, :] > query_positions[:, None],
                        torch.finfo(logits.dtype).min)
    votes = torch.softmax(logits, dim=-1)[..., :prefix].sum(dim=-2)
    scores = votes.reshape(1, kv_heads, groups, prefix).mean(dim=2)[0]
    if kernel > 1:
        scores = F.avg_pool1d(scores.unsqueeze(0), kernel_size=kernel,
                              stride=1, padding=kernel // 2)[0]
    return scores


class SnapKVCache(RetainedCache):
    """Independent per-layer, per-KV-head Top-K with a protected recent window."""

    def __init__(self, layers: int, ratio: float, window: int = 32,
                 kernel: int = 5, pooling_method: str = "average"):
        super().__init__(layers, ratio)
        if window < 1 or kernel < 1 or kernel % 2 != 1:
            raise ValueError("window must be positive and kernel must be positive odd")
        self.window = window
        self.kernel = kernel
        self.pooling_method = pooling_method
        self.score_trace: list[torch.Tensor] = []
        self.cross_layer_trace: list[torch.Tensor] = []
        self.fallback_trace: list[torch.Tensor] = []

    def start_prefill(self, token_count: int) -> None:
        super().start_prefill(token_count)
        self.score_trace = []
        self.cross_layer_trace = []
        self.fallback_trace = []

    def store_prefill(self, layer: int, query: torch.Tensor, key: torch.Tensor,
                      value: torch.Tensor, scale: float, groups: int) -> None:
        scores = (snapkv_scores(query, key, self.window, self.kernel, scale, groups)
                  if self.ratio != 1.0 else None)
        self.store_prefill_scores(layer, scores, key, value)

    def store_prefill_scores(self, layer: int, scores: torch.Tensor | None,
                             key: torch.Tensor, value: torch.Tensor,
                             stage1_mask: torch.Tensor | None = None,
                             fallback_scores: torch.Tensor | None = None) -> None:
        length = key.shape[2]
        kv_heads = key.shape[1]
        observed = min(self.window, length)
        prefix = length - observed
        if stage1_mask is None or self.ratio == 1.0:
            stage1_mask = torch.ones(prefix, dtype=torch.bool, device=key.device)
        if stage1_mask.shape != (prefix,) or stage1_mask.dtype != torch.bool:
            raise ValueError("Expected one shared Stage 1 mask per prefix token")
        self.cross_layer_trace.append(torch.cat((stage1_mask, torch.ones(
            observed, dtype=torch.bool, device=key.device))).cpu())
        if self.ratio == 1.0 or prefix == 0:
            indices = torch.arange(length, device=key.device).expand(kv_heads, -1)
        else:
            if scores is None or scores.shape != (kv_heads, prefix):
                raise ValueError("Expected one prefill score per head and prefix token")
            count = math.ceil(self.ratio * prefix)
            allowed = torch.nonzero(stage1_mask, as_tuple=False).flatten()
            if allowed.numel() < count:
                raise ValueError("Stage 1 retained fewer positions than the final budget")
            # Stable ties and chronological cache order make reruns reproducible.
            if fallback_scores is not None:
                if fallback_scores.shape != scores.shape:
                    raise ValueError("Fallback scores must match pooled scores")
                # Eligible entries always precede excluded entries; a fallback
                # fills only a quota that exceeds the eligible candidate count.
                chosen_rows = []
                for head in range(kv_heads):
                    ranked = allowed[torch.argsort(
                        scores[head, allowed], descending=True, stable=True)]
                    eligible = ranked[torch.isfinite(scores[head, ranked])]
                    if eligible.numel() < count:
                        excluded = ranked[~torch.isfinite(scores[head, ranked])]
                        refill = excluded[torch.argsort(
                            fallback_scores[head, excluded], descending=True,
                            stable=True)[:count - eligible.numel()]]
                        chosen_rows.append(torch.cat((eligible, refill)))
                    else:
                        chosen_rows.append(eligible[:count])
                chosen = torch.stack(chosen_rows)
            else:
                chosen = allowed[torch.argsort(scores[:, allowed], dim=-1,
                                               descending=True, stable=True)[:, :count]]
            chosen = chosen.sort(dim=-1).values
            tail = torch.arange(prefix, length, device=key.device).expand(kv_heads, -1)
            indices = torch.cat((chosen, tail), dim=-1)

        selected = torch.zeros((kv_heads, length), dtype=torch.bool, device=key.device)
        selected.scatter_(1, indices, True)
        score_row = torch.full((kv_heads, length), float("nan"), device=key.device)
        if self.ratio != 1.0 and prefix:
            score_row[:, :prefix] = scores
        self.score_trace.append(score_row.cpu())
        self.prefill_selected.append(selected.cpu())
        fallback_row = torch.zeros((kv_heads, length), dtype=torch.bool,
                                   device=key.device)
        if fallback_scores is not None and self.ratio != 1.0 and prefix:
            fallback_row[:, :prefix] = selected[:, :prefix] & ~torch.isfinite(scores)
        self.fallback_trace.append(fallback_row.cpu())
        gather_index = indices[None, :, :, None].expand(1, kv_heads, -1, key.shape[-1])
        self.layers[layer] = LayerKV(
            key.gather(2, gather_index).contiguous(),
            value.gather(2, gather_index).contiguous(),
            indices.to(torch.long),
            torch.empty(0, device=key.device),
        )

    def store_decode(self, layer: int, position: int, key: torch.Tensor,
                     value: torch.Tensor) -> bool:
        entry = self.layers[layer]
        assert entry is not None
        entry.keys = torch.cat((entry.keys, key), dim=2)
        entry.values = torch.cat((entry.values, value), dim=2)
        position_column = torch.full((key.shape[1], 1), position,
                                     dtype=torch.long, device=key.device)
        entry.positions = torch.cat((entry.positions, position_column), dim=1)
        self.decode_selected[layer].append(True)
        return True

    def counts(self) -> list[int]:
        return [entry.keys.shape[2] if entry is not None else 0
                for entry in self.layers]

    def save_trace(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        decoded = len(self.decode_selected[0])
        if any(len(row) != decoded for row in self.decode_selected):
            raise RuntimeError("Incomplete decode trace")
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                prefill_scores=torch.stack(self.score_trace).numpy(),
                cross_layer_stage1=torch.stack(self.cross_layer_trace).numpy(),
                prefill_selected=torch.stack(self.prefill_selected).numpy(),
                prefill_fallback_selected=torch.stack(self.fallback_trace).numpy(),
                decode_selected=np.asarray(self.decode_selected, dtype=np.bool_),
                decode_positions=np.arange(self.prompt_tokens,
                                           self.prompt_tokens + decoded),
                observation_window=self.window,
                pooling_kernel=self.kernel,
                pooling_method=self.pooling_method,
                selection_scope="per_kv_head_per_layer",
            )
        temporary.replace(path)
