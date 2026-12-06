#!/usr/bin/env python3
"""CPU checks for direct cross-head selection without cross-layer pruning."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.cross_head_snapkv import select_cross_head
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def main():
    scores = torch.tensor([
        [10., 9., 8., 7., 6., 5., 4., 3., 2., 1.],
        [10., 2., 8., 3., 7., 4., 6., 5., 1., 0.],
    ])
    candidates, selected, _ = select_cross_head(
        scores, 0.30, candidate_multiplier=1.0)
    assert torch.equal(candidates, selected)
    assert int(selected.sum()) == 6
    assert bool(selected[:, 0].all())
    assert bool(selected[0, 1]) and not bool(selected[1, 1])
    assert not bool(selected[:, 9].any())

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
    shared = SharedPrefillSnapKVQwen(model, "cross_head_only", window=3)
    snapshot = shared.prefill(prompt)
    assert snapshot.stage1_masks is None
    assert shared.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids
    for ratio in (0.10, 0.05, 0.01):
        result = shared.decode_ratio(snapshot, ratio, 5, None)
        expected = 2 * (3 + int(np.ceil(ratio * 10)))
        assert all(sum(counts) == expected for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                assert trace["cross_layer_stage1"].all()
                assert np.array_equal(trace["stage1_candidates"],
                                      trace["prefill_selected"])
                assert trace["prefill_selected"][:, :, -3:].all()
                assert int(trace["pooling_kernel"]) == 1
    print("PASS: direct cross-head rules, exact budgets, full-cache match, shared prefill")


if __name__ == "__main__":
    main()
