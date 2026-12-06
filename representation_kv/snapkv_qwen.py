"""Qwen2.5 attention with full-context prefill and SnapKV cache selection."""

from __future__ import annotations

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from .chunked_attention import chunked_sdpa, prefill_chunk_size
from .qwen import CompressedQwen
from .snapkv import SnapKVCache


class SnapKVQwen(CompressedQwen):
    def __init__(self, model: torch.nn.Module, ratio: float,
                 window: int = 32, kernel: int = 5):
        super().__init__(model, ratio)
        self.cache = SnapKVCache(model.config.num_hidden_layers, ratio,
                                 window, kernel)

    def _attention(self, module, hidden_states, position_embeddings,
                   attention_mask, past_key_values=None, cache_position=None,
                   **kwargs):
        if hidden_states.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported")
        if attention_mask is not None:
            raise ValueError("Pass the explicit no-padding mask mapping")
        sequence_length = hidden_states.shape[1]
        shape = (1, sequence_length, -1, module.head_dim)
        query = module.q_proj(hidden_states).view(shape).transpose(1, 2)
        key = module.k_proj(hidden_states).view(shape).transpose(1, 2)
        value = module.v_proj(hidden_states).view(shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        layer = module.layer_idx
        if self.phase == "prefill":
            all_key, all_value = key, value
            causal = True
        else:
            old = self.cache.layers[layer]
            assert old is not None and sequence_length == 1
            all_key = torch.cat((old.keys, key), dim=2)
            all_value = torch.cat((old.values, value), dim=2)
            causal = False
        groups = module.num_key_value_groups
        output = chunked_sdpa(
            query, repeat_kv(all_key, groups), repeat_kv(all_value, groups),
            is_causal=causal, scale=module.scaling,
            chunk_size=prefill_chunk_size(),
        )
        output = module.o_proj(output.transpose(1, 2).reshape(1, sequence_length, -1))
        if self.phase == "prefill":
            self._store_prefill(layer, query, key, value, module.scaling, groups)
        else:
            assert cache_position is not None and cache_position.numel() == 1
            self.cache.store_decode(layer, int(cache_position.item()), key, value)
        return output, None

    def _store_prefill(self, layer, query, key, value, scale, groups):
        self.cache.store_prefill(layer, query, key, value, scale, groups)
