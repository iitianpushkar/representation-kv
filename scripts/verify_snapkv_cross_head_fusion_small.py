#!/usr/bin/env python3
"""CPU checks for pooled/relative score fusion and shared-prefill decoding."""

from dataclasses import replace
from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.snapkv import SnapKVCache
from representation_kv.snapkv_cross_head_fusion import fused_snapkv_scores


def check_scores():
    raw = torch.tensor([[0.1, 0.9, 0.2, 0.1, 0.1],
                        [0.1, 0.2, 0.9, 0.1, 0.1]])
    fused, pooled_pct, raw_pct, relative = fused_snapkv_scores(raw, 5, 0.5)
    assert pooled_pct[0, 1] == pooled_pct[0, 2]
    assert pooled_pct[1, 1] == pooled_pct[1, 2]
    assert fused[0, 1] > fused[0, 2]
    assert fused[1, 2] > fused[1, 1]
    assert torch.allclose(relative[0], (1 + raw_pct[0] - raw_pct[1]) / 2)
    assert torch.allclose(fused, 0.5 * pooled_pct + 0.5 * relative)
    assert torch.equal(fused_snapkv_scores(raw, 5, 0)[0], pooled_pct)
    assert torch.equal(fused_snapkv_scores(raw, 5, 1)[0], relative)
    assert torch.isfinite(fused).all()
    for alpha in (0.2, 0.5, 0.8, 1.0):
        actual = fused_snapkv_scores(raw, 5, alpha)[0]
        assert torch.allclose(actual, (1 - alpha) * pooled_pct + alpha * relative)

    key = torch.zeros((1, 2, 6, 4))
    cache = SnapKVCache(1, 0.2, window=1, kernel=5,
                        pooling_method="maxpool_cross_head_fusion")
    cache.start_prefill(6)
    cache.store_prefill_scores(0, fused, key, key)
    selected = cache.prefill_selected[0]
    assert selected.sum(dim=1).tolist() == [2, 2]
    assert selected[:, -1].all()  # Recent token is protected.
    assert selected[0, 1] and selected[1, 2]
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.npz"
        cache.save_trace(path)
        with np.load(path) as trace:
            assert str(trace["pooling_method"]) == "maxpool_cross_head_fusion"
            assert int(trace["pooling_kernel"]) == 5

    for invalid_alpha in (-0.1, 1.1):
        try:
            fused_snapkv_scores(raw, 5, invalid_alpha)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid alpha was accepted")


def check_shared_prefill():
    torch.manual_seed(537)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 45))
    prefiller = SharedPrefillSnapKVQwen(model, "snapkv_no_pool", window=3,
                                       snapkv_kernel=1)
    fused_decoder = SharedPrefillSnapKVQwen(model, "snapkv_fused", window=3,
                                           snapkv_kernel=5)
    snapshot = prefiller.prefill(prompt)
    historical = prompt.shape[1] - 3
    fused_snapshots = [replace(snapshot, scores=[
        fused_snapkv_scores(s, 5, alpha)[0] for s in snapshot.scores])
        for alpha in (0.2, 0.5, 0.8, 1.0)]
    for ratio in (0.30, 0.20, 0.10, 0.05, 0.01):
        for scores in fused_snapshots:
            result = fused_decoder.decode_ratio(scores, ratio, 4, None)
            expected = math.ceil(ratio * historical) + 3
            assert result.layer_counts_prefill == [expected] * config.num_hidden_layers
            assert result.head_counts_prefill is None
            assert len(result.token_ids) > 0
            for mask in fused_decoder.cache.prefill_selected:
                assert mask.sum(dim=1).tolist() == [expected, expected]
                assert mask[:, -3:].all()


if __name__ == "__main__":
    check_scores()
    check_shared_prefill()
    print("PASS: four fusion alphas, pooled ties, per-head budgets, recent window, shared prefill")
