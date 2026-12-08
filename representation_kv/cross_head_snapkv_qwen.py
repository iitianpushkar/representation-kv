"""Qwen2.5 decode with independently sized KV-head caches."""

from __future__ import annotations

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .chunked_attention import chunked_sdpa, prefill_chunk_size
from .cross_head_snapkv import CrossHeadSnapKVCache
from .snapkv_qwen import SnapKVQwen


class CrossHeadSnapKVQwen(SnapKVQwen):
    def __init__(self, model: torch.nn.Module, ratio: float, window: int = 32,
                 low: float = 0.30, high: float = 0.70,
                 closeness: float = 0.15, candidate_multiplier: float = 1.20):
        super().__init__(model, ratio, window, kernel=1)
        if model.config.num_key_value_heads != 2:
            raise ValueError("This experiment requires Qwen with two KV heads")
        self.cache = CrossHeadSnapKVCache(
            model.config.num_hidden_layers, ratio, window, low, high,
            closeness, candidate_multiplier)

    def _attention(self, module, hidden_states, position_embeddings,
                   attention_mask, past_key_values=None, cache_position=None,
                   **kwargs):
        if self.phase == "prefill":
            return super()._attention(
                module, hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, cache_position=cache_position,
                **kwargs)
        if hidden_states.shape[0] != 1 or hidden_states.shape[1] != 1:
            raise ValueError("Decode requires batch size one and one query token")
        if attention_mask is not None:
            raise ValueError("Pass the explicit no-padding mask mapping")
        shape = (1, 1, -1, module.head_dim)
        query = module.q_proj(hidden_states).view(shape).transpose(1, 2)
        key = module.k_proj(hidden_states).view(shape).transpose(1, 2)
        value = module.v_proj(hidden_states).view(shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        layer = module.layer_idx
        old = self.cache.layers[layer]
        assert old is not None
        groups = module.num_key_value_groups
        outputs = []
        for head in range(len(old.keys)):
            all_key = torch.cat((old.keys[head], key[:, head:head + 1]), dim=2)
            all_value = torch.cat((old.values[head], value[:, head:head + 1]), dim=2)
            outputs.append(chunked_sdpa(
                query[:, head * groups:(head + 1) * groups],
                all_key.repeat_interleave(groups, dim=1),
                all_value.repeat_interleave(groups, dim=1),
                is_causal=False, scale=module.scaling,
                chunk_size=prefill_chunk_size(),
            ))
        output = torch.cat(outputs, dim=1)
        output = module.o_proj(output.transpose(1, 2).reshape(1, 1, -1))
        assert cache_position is not None and cache_position.numel() == 1
        self.cache.store_decode(layer, int(cache_position.item()), key, value)
        return output, None
