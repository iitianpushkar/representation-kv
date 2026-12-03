#!/usr/bin/env python3
"""CPU correctness check for prefill-only attention-rank retention."""

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.attention_rank_qwen import AttentionRankQwen
from representation_kv.qwen import generate_full


def main():
    torch.manual_seed(123)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 13))
    full = generate_full(model, prompt, 5, None)
    exact = AttentionRankQwen(model, 1.0, window=3).generate(
        prompt, 5, None)
    assert full.token_ids == exact.token_ids
    assert exact.layer_counts_prefill == [13] * 4
    assert exact.layer_counts_final == [17] * 4

    compressed = AttentionRankQwen(model, 0.5, window=3)
    result = compressed.generate(prompt, 5, None)
    assert result.layer_counts_prefill == [13, 8, 8, 8]
    assert result.layer_counts_final == [17, 12, 12, 12]
    assert result.kv_bytes_prefill < full.kv_bytes_prefill
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.npz"
        compressed.cache.save_trace(path)
        with np.load(path) as trace:
            assert int(trace["pooling_kernel"]) == 1
            percentile = trace["prefill_percentile"][:, :10]
            delta = trace["prefill_delta"][:, :10]
            selected = trace["prefill_selected"][:, :10]
            prior = trace["prefill_reference_layer"][:, :10]
            assert selected.sum(axis=1).tolist() == [10, 5, 5, 5]
            assert trace["prefill_selected"][:, 10:].all()
            assert trace["decode_selected"].all()
            for layer in range(1, 4):
                expected = percentile[layer] - percentile[prior[layer],
                                                           np.arange(10)]
                assert np.allclose(delta[layer], expected, atol=1e-6)
                assert selected[layer, np.argsort(-delta[layer], kind="stable")[:5]].all()
    print("PASS: full-cache match, prefill Top-K, last-retained references, and decode append")


if __name__ == "__main__":
    main()
