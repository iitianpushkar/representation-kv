#!/usr/bin/env python3
"""CPU checks for cross-head candidates, budget, and unequal-length decode."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.cross_head_snapkv import select_cross_head
from representation_kv.cross_head_snapkv_qwen import CrossHeadSnapKVQwen
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def main():
    scores = torch.tensor([
        [10., 9., 8., 7., 6., 5., 4., 3., 2., 1.],
        [10., 2., 8., 3., 7., 4., 6., 5., 1., 0.],
    ])
    candidates, selected, percentiles = select_cross_head(scores, 0.3)
    assert candidates.shape == selected.shape == percentiles.shape == (2, 10)
    assert int(selected.sum()) == 6
    assert bool((selected & ~candidates).any()) is False
    assert candidates[:, 0].all()  # high and close in both heads
    assert candidates[0, 1] and not candidates[1, 1]  # clear head-0 winner
    assert not candidates[:, 9].any()  # low in both heads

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
    exact = CrossHeadSnapKVQwen(model, 1.0, window=3).generate(prompt, 5, None)
    assert exact.token_ids == full.token_ids
    assert exact.head_counts_prefill == [[13, 13]] * 4
    assert exact.head_counts_final == [[17, 17]] * 4

    compressed = CrossHeadSnapKVQwen(model, 0.5, window=3)
    result = compressed.generate(prompt, 5, None)
    assert all(sum(row) == 16 for row in result.head_counts_prefill)
    assert all(sum(row) == 24 for row in result.head_counts_final)
    assert result.kv_bytes_prefill < full.kv_bytes_prefill
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.npz"
        compressed.cache.save_trace(path)
        with np.load(path) as trace:
            stage1 = trace["stage1_candidates"]
            final = trace["prefill_selected"]
            assert stage1.shape == final.shape == (4, 2, 13)
            assert (final & ~stage1).sum() == 0
            assert final[:, :, -3:].all()
            assert (final.sum(axis=(1, 2)) == 16).all()
            assert trace["decode_selected"].all()
            assert int(trace["pooling_kernel"]) == 1
    for method in ("snapkv", "snapkv_no_pool", "cross_head_snapkv"):
        shared = SharedPrefillSnapKVQwen(model, method, window=3)
        snapshot = shared.prefill(prompt)
        for ratio in (0.10, 0.05, 0.01):
            actual = shared.decode_ratio(snapshot, ratio, 5, None)
            if method == "cross_head_snapkv":
                expected = CrossHeadSnapKVQwen(model, ratio, window=3).generate(
                    prompt, 5, None)
            else:
                from representation_kv.snapkv_qwen import SnapKVQwen
                expected = SnapKVQwen(model, ratio, window=3,
                                      kernel=5 if method == "snapkv" else 1).generate(
                    prompt, 5, None)
            assert actual.token_ids == expected.token_ids, (method, ratio)
            assert actual.kv_bytes_prefill == expected.kv_bytes_prefill
            assert actual.cache_build_seconds >= 0
        assert snapshot.prompt_tokens == prompt.shape[1]
    print("PASS: candidates, budgets, decode, full-cache match, and shared prefill")


if __name__ == "__main__":
    main()
