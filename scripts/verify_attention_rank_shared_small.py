#!/usr/bin/env python3
"""CPU equivalence check: shared prefill versus one prefill per ratio."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.attention_rank_qwen import (
    AttentionRankQwen, SharedPrefillAttentionRankQwen,
)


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
    shared = SharedPrefillAttentionRankQwen(model, window=3, kernel=1)
    snapshot = shared.prefill(prompt)
    assert len(snapshot.keys) == config.num_hidden_layers
    assert len(snapshot.percentiles) == config.num_hidden_layers

    for ratio in (1.0, 0.5, 0.1):
        original = AttentionRankQwen(model, ratio, window=3, kernel=1)
        expected = original.generate(prompt, 5, None)
        actual = shared.decode_ratio(snapshot, ratio, 5, None)
        assert actual.token_ids == expected.token_ids, ratio
        assert actual.layer_counts_prefill == expected.layer_counts_prefill, ratio
        assert actual.layer_counts_final == expected.layer_counts_final, ratio
        assert actual.kv_bytes_prefill == expected.kv_bytes_prefill, ratio
        assert actual.kv_bytes_final == expected.kv_bytes_final, ratio
        assert actual.cache_build_seconds >= 0
        assert actual.prefill_seconds >= actual.cache_build_seconds
        assert torch.equal(torch.stack(shared.cache.prefill_selected),
                           torch.stack(original.cache.prefill_selected)), ratio
        assert torch.equal(torch.stack(shared.cache.prefill_reference_layers),
                           torch.stack(original.cache.prefill_reference_layers)), ratio
        torch.testing.assert_close(torch.stack(shared.cache.delta_trace),
                                   torch.stack(original.cache.delta_trace),
                                   equal_nan=True)
    print("PASS: one prefill reproduces three independent ratio runs")


if __name__ == "__main__":
    main()
