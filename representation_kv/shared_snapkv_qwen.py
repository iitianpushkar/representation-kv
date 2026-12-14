"""One exact prompt prefill and SnapKV score pass for several cache ratios."""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from .cross_head_snapkv import CrossHeadSnapKVCache
from .cross_head_snapkv_qwen import CrossHeadSnapKVQwen
from .cross_layer_stage1 import cross_layer_stage1
from .pyramid_budget import pyramid_all_layer_counts
from .qwen import GenerationResult, _sync
from .snapkv import SnapKVCache, snapkv_scores
from .snapkv_qwen import SnapKVQwen


@dataclass
class SnapKVPrefill:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    scores: list[torch.Tensor]
    first_token: torch.Tensor
    prompt_tokens: int
    seconds: float
    stage1_masks: list[torch.Tensor] | None = None
    stage1_seconds: float = 0.0
    raw_scores: list[torch.Tensor] | None = None


class SharedPrefillSnapKVQwen(SnapKVQwen):
    """Capture full prompt K/V once; build and decode each requested ratio."""

    def __init__(self, model: torch.nn.Module, method: str, window: int = 32,
                 snapkv_kernel: int = 5, low: float = 0.30,
                 high: float = 0.70, closeness: float = 0.15,
                 candidate_multiplier: float = 1.20,
                 pyramid_beta: float = 4.0,
                 normalization: str = "percentile",
                 neighborhood_width: int = 5):
        if method not in ("snapkv", "snapkv_no_pool", "snapkv_maxpool",
                          "snapkv_fused",
                          "snapkv_similarity_maxpool", "cross_head_snapkv",
                          "cross_head_only", "global_raw_topk", "random_global_topk",
                          "progressive_cross_head", "progressive_cross_head_neighborhood",
                          "cross_head_pyramid",
                          "cross_layer_cross_head", "cross_layer_stage2_only",
                          "cross_layer_pooled_stage3"):
            raise ValueError(f"Unsupported shared-prefill method: {method}")
        kernel = (snapkv_kernel if method in ("snapkv", "cross_layer_pooled_stage3")
                  else 1)
        super().__init__(model, 1.0, window, kernel)
        self.method = method
        self.window = window
        self.snapkv_kernel = snapkv_kernel
        self.scoring_kernel = kernel
        self.low = low
        self.high = high
        self.closeness = closeness
        self.candidate_multiplier = candidate_multiplier
        self.pyramid_beta = pyramid_beta
        self.normalization = normalization
        self.neighborhood_width = neighborhood_width
        self._keys: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._scores: list[torch.Tensor] = []
        self._queries: list[torch.Tensor] = []
        self._random_seed = 0

    def _store_prefill(self, layer, query, key, value, scale, groups):
        if layer != len(self._keys):
            raise RuntimeError("Expected transformer layers in forward order")
        self._keys.append(key)
        self._values.append(value)
        if self.method == "random_global_topk":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self._random_seed + layer)
            prefix = max(key.shape[2] - min(self.window, key.shape[2]), 0)
            self._scores.append(torch.rand((key.shape[1], prefix),
                                           generator=generator).to(key.device))
        elif self.method == "cross_layer_pooled_stage3":
            self._queries.append(query[:, :, -min(self.window, key.shape[2]):].contiguous())
            self._scores.append(snapkv_scores(
                query, key, self.window, 1, scale, groups))
        else:
            self._scores.append(snapkv_scores(
                query, key, self.window, self.scoring_kernel, scale, groups))

    def _attention(self, module, hidden_states, position_embeddings,
                   attention_mask, past_key_values=None, cache_position=None,
                   **kwargs):
        if self.phase == "decode" and self.method in (
                "cross_head_snapkv", "cross_head_only", "global_raw_topk",
                "random_global_topk", "progressive_cross_head",
                "progressive_cross_head_neighborhood", "cross_head_pyramid",
                "cross_layer_cross_head",
                "cross_layer_stage2_only"):
            return CrossHeadSnapKVQwen._attention(
                self, module, hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, cache_position=cache_position,
                **kwargs)
        return super()._attention(
            module, hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, cache_position=cache_position,
            **kwargs)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, random_seed: int = 0) -> SnapKVPrefill:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Expected input_ids [1, nonempty_prompt]")
        self._keys, self._values, self._scores, self._queries = [], [], [], []
        self._random_seed = random_seed
        device = input_ids.device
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
            raise RuntimeError("Prefill did not capture every transformer layer")
        stage1_masks = None
        stage1_seconds = 0.0
        if self.method in ("cross_layer_cross_head", "cross_layer_stage2_only",
                           "cross_layer_pooled_stage3"):
            _sync(device)
            stage1_start = time.perf_counter()
            stage1_masks, _, _ = cross_layer_stage1(self._scores, ratio=0.70)
            _sync(device)
            stage1_seconds = time.perf_counter() - stage1_start
        if self.method == "cross_layer_pooled_stage3":
            assert stage1_masks is not None
            raw_scores = self._scores
            _sync(device)
            score_start = time.perf_counter()
            pooled_scores = []
            for layer, (key, layer_scores, mask, query_window) in enumerate(zip(
                    self._keys, self._scores, stage1_masks, self._queries)):
                prefix = layer_scores.shape[1]
                allowed = torch.nonzero(mask, as_tuple=False).flatten()
                tail = torch.arange(prefix, key.shape[2], device=key.device)
                reduced_key = key.index_select(2, torch.cat((allowed, tail)))
                module = self.model.model.layers[layer].self_attn
                reduced_scores = snapkv_scores(
                    query_window, reduced_key, self.window,
                    self.scoring_kernel, module.scaling,
                    module.num_key_value_groups)
                restored = torch.full_like(layer_scores, float("nan"))
                restored[:, allowed] = reduced_scores
                pooled_scores.append(restored)
            self._scores = pooled_scores
            _sync(device)
            seconds += time.perf_counter() - score_start
        else:
            raw_scores = None
        snapshot = SnapKVPrefill(
            self._keys, self._values, self._scores,
            output.logits[:, -1].argmax(dim=-1, keepdim=True),
            input_ids.shape[1], seconds + stage1_seconds,
            stage1_masks, stage1_seconds, raw_scores,
        )
        self._keys, self._values, self._scores, self._queries = [], [], [], []
        return snapshot

    @torch.inference_mode()
    def decode_ratio(self, snapshot: SnapKVPrefill, ratio: float,
                     max_new_tokens: int, eos_token_id: int | None) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.method in ("cross_head_snapkv", "cross_head_only", "global_raw_topk",
                           "random_global_topk", "progressive_cross_head",
                           "progressive_cross_head_neighborhood",
                           "cross_head_pyramid", "cross_layer_cross_head",
                           "cross_layer_stage2_only"):
            layer_counts = (pyramid_all_layer_counts(
                max(snapshot.prompt_tokens - self.window, 0),
                len(snapshot.keys), ratio, self.pyramid_beta)
                if self.method == "cross_head_pyramid" else None)
            cache = CrossHeadSnapKVCache(
                len(snapshot.keys), ratio, self.window,
                self.low, self.high, self.closeness,
                1.0 if self.method in ("cross_head_only", "cross_head_pyramid",
                                       "cross_layer_stage2_only", "global_raw_topk",
                                       "random_global_topk", "progressive_cross_head",
                                       "progressive_cross_head_neighborhood")
                else self.candidate_multiplier,
                layer_historical_counts=layer_counts,
                selection_rule=("global_raw_topk" if self.method == "global_raw_topk"
                                else "random_global_topk" if self.method == "random_global_topk"
                                else "progressive_cross_head" if self.method == "progressive_cross_head"
                                else "progressive_cross_head_neighborhood"
                                if self.method == "progressive_cross_head_neighborhood"
                                else "percentile"),
                normalization=self.normalization,
                neighborhood_width=self.neighborhood_width)
        else:
            paired_max = self.method in ("snapkv_maxpool", "snapkv_similarity_maxpool",
                                         "snapkv_fused")
            cache = SnapKVCache(
                len(snapshot.keys), ratio, self.window,
                self.snapkv_kernel if paired_max else self.scoring_kernel,
                ("similarity_aware_max" if self.method == "snapkv_similarity_maxpool"
                 else "maxpool_cross_head_fusion" if self.method == "snapkv_fused"
                 else "max" if paired_max else "average"))
        device = snapshot.first_token.device
        _sync(device)
        start = time.perf_counter()
        cache.start_prefill(snapshot.prompt_tokens)
        for layer, (key, value, scores) in enumerate(zip(
                snapshot.keys, snapshot.values, snapshot.scores)):
            if self.method in ("cross_layer_cross_head", "cross_layer_stage2_only",
                               "cross_layer_pooled_stage3"):
                assert snapshot.stage1_masks is not None
                cache.store_prefill_scores(
                    layer, scores, key, value, snapshot.stage1_masks[layer])
            elif self.method == "snapkv_similarity_maxpool":
                cache.store_prefill_scores(
                    layer, scores, key, value,
                    fallback_scores=(snapshot.raw_scores[layer]
                                     if snapshot.raw_scores is not None else None))
            else:
                cache.store_prefill_scores(layer, scores, key, value)
        cache.finish_token_pass()
        _sync(device)
        cache_build_seconds = time.perf_counter() - start
        self.cache = cache
        counts_prefill = cache.counts()
        head_counts_prefill = (cache.head_counts()
                               if hasattr(cache, "head_counts") else None)
        kv_bytes_prefill = cache.kv_bytes()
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
            head_counts_prefill,
            cache.head_counts() if hasattr(cache, "head_counts") else None,
        )
