#!/usr/bin/env python3
"""CPU checks for the two cross-layer ablations and their exact budgets."""

from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def main():
    torch.manual_seed(123)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 13))
    full = generate_full(model, prompt, 5, None)
    pooled = SharedPrefillSnapKVQwen(
        model, "cross_layer_pooled_stage3", window=3, snapkv_kernel=5)
    stage2 = SharedPrefillSnapKVQwen(model, "cross_layer_stage2_only", window=3)
    snapshot = pooled.prefill(prompt)
    assert snapshot.stage1_masks is not None and snapshot.raw_scores is not None
    assert len(snapshot.raw_scores) == config.num_hidden_layers
    assert all(raw.shape == scores.shape for raw, scores in zip(
        snapshot.raw_scores, snapshot.scores))
    assert snapshot.stage1_masks[0].all()
    assert all(int(mask.sum()) == 7 for mask in snapshot.stage1_masks[1:])
    for scores, mask in zip(snapshot.scores[1:], snapshot.stage1_masks[1:]):
        assert torch.isnan(scores[:, ~mask]).all()
        assert torch.isfinite(scores[:, mask]).all()
    raw_snapshot = replace(snapshot, scores=snapshot.raw_scores)
    methods = (("cross_layer_stage2_only", stage2, raw_snapshot),
               ("cross_layer_pooled_stage3", pooled, snapshot))
    for method, shared, method_snapshot in methods:
        assert shared.decode_ratio(method_snapshot, 1.0, 5, None).token_ids == full.token_ids
        for ratio in (0.10, 0.05, 0.01):
            result = shared.decode_ratio(method_snapshot, ratio, 5, None)
            per_head = 3 + int(np.ceil(ratio * 10))
            if method == "cross_layer_stage2_only":
                assert all(sum(row) == 2 * per_head
                           for row in result.head_counts_prefill)
            else:
                assert result.layer_counts_prefill == [per_head] * 4
            with TemporaryDirectory() as folder:
                path = Path(folder) / "trace.npz"
                shared.cache.save_trace(path)
                with np.load(path) as trace:
                    stage1 = trace["cross_layer_stage1"]
                    final = trace["prefill_selected"]
                    assert stage1.shape == (4, 13)
                    assert final.shape == (4, 2, 13)
                    assert not (final & ~stage1[:, None, :]).any()
                    assert final[:, :, -3:].all()
                    if method == "cross_layer_stage2_only":
                        assert np.array_equal(trace["stage1_candidates"], final)
                        assert int(trace["pooling_kernel"]) == 1
                    else:
                        assert int(trace["pooling_kernel"]) == 5
                        for layer in range(1, 4):
                            assert np.isnan(trace["prefill_scores"][
                                layer, :, :10][:, ~stage1[layer, :10]]).all()
    print("PASS: one shared prefill and Stage 1, direct Stage 2, pooled Stage 3, budgets")


if __name__ == "__main__":
    main()
