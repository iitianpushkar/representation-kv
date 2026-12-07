#!/usr/bin/env python3
"""CPU checks for seeded global random selection over historical KV entries."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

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
    prompt = torch.randint(0, 128, (1, 45))
    full = generate_full(model, prompt, 5, None)
    shared = SharedPrefillSnapKVQwen(model, "random_global_topk", window=3)
    snapshot = shared.prefill(prompt, random_seed=71)
    repeated = shared.prefill(prompt, random_seed=71)
    changed = shared.prefill(prompt, random_seed=72)
    assert all(torch.equal(a, b) for a, b in zip(snapshot.scores, repeated.scores))
    assert any(not torch.equal(a, b) for a, b in zip(snapshot.scores, changed.scores))
    assert shared.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids
    previous = None
    for ratio in (0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01):
        result = shared.decode_ratio(snapshot, ratio, 5, None)
        expected = 2 * (3 + int(np.ceil(ratio * (prompt.shape[1] - 3))))
        assert all(sum(counts) == expected for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                assert selected[:, :, -3:].all()
                assert np.array_equal(trace["stage1_candidates"], selected)
                assert str(trace["selection_scope"]) == "global_random_head_token_topk"
                if previous is not None:
                    assert not np.any(selected & ~previous)
                previous = selected.copy()
    print("PASS: seeded global random Top-K, nested masks, exact budgets, full-cache match")


if __name__ == "__main__":
    main()
