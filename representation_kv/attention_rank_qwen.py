"""Qwen attention with post-prefill cross-layer attention-rank selection."""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from .attention_rank import AttentionRankCache, attention_percentiles
from .chunked_attention import chunked_sdpa, prefill_chunk_size
from .pyramid_budget import pyramid_historical_counts
from .qwen import CompressedQwen, GenerationResult, _sync


@dataclass
class AttentionRankPrefill:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    percentiles: list[torch.Tensor]
    first_token: torch.Tensor
    prompt_tokens: int
    seconds: float


class AttentionRankQwen(CompressedQwen):
    def __init__(self, model: torch.nn.Module, ratio: float, window: int = 32,
                 kernel: int = 1):
        super().__init__(model, ratio)
        self.cache = AttentionRankCache(model.config.num_hidden_layers, ratio,
                                        window, kernel)

    def _attention(
        self, module, hidden_states, position_embeddings, attention_mask,
        past_key_values=None, cache_position=None, **kwargs,
    ):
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
            self._store_prefill(layer, query, key, value,
                                module.scaling, groups)
        else:
            assert cache_position is not None and cache_position.numel() == 1
            self.cache.store_decode(layer, int(cache_position.item()),
                                    hidden_states, key, value)
        return output, None

    def _store_prefill(self, layer, query, key, value, scale, groups):
        self.cache.store_prefill(layer, query, key, value, scale, groups)


class SharedPrefillAttentionRankQwen(AttentionRankQwen):
    """One exact prompt prefill, followed by independent ratio decodes."""

    def __init__(self, model: torch.nn.Module, window: int = 32,
                 kernel: int = 1, pyramid_beta: float | None = None):
        super().__init__(model, 1.0, window, kernel)
        if pyramid_beta is not None and pyramid_beta < 1:
            raise ValueError("Pyramid beta must be at least one")
        self.pyramid_beta = pyramid_beta
        self._keys: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._percentiles: list[torch.Tensor] = []

    def _store_prefill(self, layer, query, key, value, scale, groups):
        if layer != len(self._keys):
            raise RuntimeError("Expected transformer layers in forward order")
        self._keys.append(key)
        self._values.append(value)
        self._percentiles.append(attention_percentiles(
            query, key, self.cache.window, self.cache.kernel, scale, groups))

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> AttentionRankPrefill:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [1, T] with T > 0")
        device = input_ids.device
        # Release the previous ratio cache before retaining this prompt's
        # full per-layer K/V tensors.
        self.cache = AttentionRankCache(
            self.model.config.num_hidden_layers, 1.0,
            self.cache.window, self.cache.kernel,
        )
        self._keys, self._values, self._percentiles = [], [], []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.phase = "prefill"
        with self._patched():
            _sync(device)
            start = time.perf_counter()
            output = self.model(
                input_ids=input_ids,
                attention_mask={"full_attention": None},
                use_cache=False,
                logits_to_keep=1,
            )
            _sync(device)
            seconds = time.perf_counter() - start
        if len(self._keys) != self.model.config.num_hidden_layers:
            raise RuntimeError("Prefill did not record every transformer layer")
        first_token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        snapshot = AttentionRankPrefill(
            self._keys, self._values, self._percentiles,
            first_token, input_ids.shape[1], seconds,
        )
        self._keys, self._values, self._percentiles = [], [], []
        return snapshot

    @torch.inference_mode()
    def decode_ratio(self, snapshot: AttentionRankPrefill, ratio: float,
                     max_new_tokens: int, eos_token_id: int | None) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        layer_counts = (pyramid_historical_counts(
            max(snapshot.prompt_tokens - self.cache.window, 0),
            len(snapshot.keys), ratio, self.pyramid_beta)
            if self.pyramid_beta is not None else None)
        cache = AttentionRankCache(len(snapshot.keys), ratio,
                                   self.cache.window, self.cache.kernel,
                                   layer_counts=layer_counts)
        device = snapshot.first_token.device
        _sync(device)
        build_start = time.perf_counter()
        cache.start_prefill(snapshot.prompt_tokens)
        for layer, (key, value, percentiles) in enumerate(zip(
                snapshot.keys, snapshot.values, snapshot.percentiles)):
            cache.store_prefill_percentiles(layer, percentiles, key, value)
        cache.finish_token_pass()
        _sync(device)
        cache_build_seconds = time.perf_counter() - build_start
        self.cache = cache
        kv_bytes_prefill = cache.kv_bytes()
        counts_prefill = cache.counts()
        next_id = snapshot.first_token
        tokens: list[int] = []
        decode_seconds = 0.0
        with self._patched():
            for step in range(max_new_tokens):
                token = int(next_id.item())
                tokens.append(token)
                if token == eos_token_id or step + 1 == max_new_tokens:
                    break
                self.phase = "decode"
                cache.start_decode_token()
                position = snapshot.prompt_tokens + step
                position_tensor = torch.tensor([position], device=device)
                _sync(device)
                start = time.perf_counter()
                output = self.model(
                    input_ids=next_id,
                    attention_mask={"full_attention": None},
                    cache_position=position_tensor,
                    position_ids=position_tensor.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=1,
                )
                _sync(device)
                decode_seconds += time.perf_counter() - start
                cache.finish_token_pass()
                next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        return GenerationResult(
            tokens, snapshot.seconds + cache_build_seconds,
            decode_seconds, kv_bytes_prefill,
            cache.kv_bytes(), cache.metadata_bytes(), counts_prefill,
            cache.counts(),
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            cache_build_seconds,
        )
