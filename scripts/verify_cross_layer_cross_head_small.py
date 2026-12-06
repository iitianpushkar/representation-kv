#!/usr/bin/env python3
"""CPU checks for the three-stage hybrid and shared-ratio generation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.attention_rank import (
    AttentionRankCache, attention_percentiles,
)
from representation_kv.cross_layer_stage1 import (
    attention_rank_percentiles, cross_layer_stage1,
)
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.snapkv import snapkv_scores


def main():
    torch.manual_seed(7)
    query = torch.randn(1, 8, 13, 8)
    key = torch.randn(1, 2, 13, 8)
    scores = snapkv_scores(query, key, window=3, kernel=1,
                           scale=8**-0.5, groups=4)
    original = attention_percentiles(query, key, window=3, kernel=1,
                                     scale=8**-0.5, groups=4)
    torch.testing.assert_close(attention_rank_percentiles(scores), original)

    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 13))
    full = generate_full(model, prompt, 5, None)
    hybrid = SharedPrefillSnapKVQwen(model, "cross_layer_cross_head", window=3)
    snapshot = hybrid.prefill(prompt)
    assert snapshot.stage1_masks is not None
    assert snapshot.stage1_masks[0].all()
    assert all(int(mask.sum()) == 7 for mask in snapshot.stage1_masks[1:])
    assert hybrid.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids

    masks, ranks, _ = cross_layer_stage1(snapshot.scores, ratio=0.70)
    reference = AttentionRankCache(4, 0.70, window=3, kernel=1)
    reference.start_prefill(13)
    for layer, percentile in enumerate(ranks):
        kv = torch.zeros(1, 2, 13, 8)
        reference.store_prefill_percentiles(layer, percentile, kv, kv)
        torch.testing.assert_close(reference.prefill_selected[layer][:10], masks[layer])

    for ratio in (0.10, 0.05, 0.01):
        result = hybrid.decode_ratio(snapshot, ratio, 5, None)
        expected = 2 * (3 + int(np.ceil(ratio * 10)))
        assert all(sum(row) == expected for row in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            hybrid.cache.save_trace(path)
            with np.load(path) as trace:
                stage1 = trace["cross_layer_stage1"]
                stage2 = trace["stage1_candidates"]
                stage3 = trace["prefill_selected"]
                assert stage1.shape == (4, 13)
                assert stage2.shape == stage3.shape == (4, 2, 13)
                assert stage1[0].all()
                assert (stage1[1:, :10].sum(axis=1) == 7).all()
                assert not (stage2 & ~stage1[:, None, :]).any()
                assert not (stage3 & ~stage2).any()
                assert stage3[:, :, -3:].all()
    print("PASS: cross-layer rule, nested masks, exact budgets, and shared prefill")


if __name__ == "__main__":
    main()
