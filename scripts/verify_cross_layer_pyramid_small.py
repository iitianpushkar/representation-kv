#!/usr/bin/env python3
"""Check the Stage 1-only pyramidal budgets and cache traces on a tiny Qwen."""

from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.attention_rank_qwen import SharedPrefillAttentionRankQwen
from representation_kv.pyramid_budget import pyramid_historical_counts
from representation_kv.qwen import generate_full


def main():
    assert pyramid_historical_counts(1000, 8, .01, 4) == [
        1000, 18, 15, 13, 10, 7, 5, 2,
    ]
    torch.manual_seed(123)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 103))
    window = 3
    prefix = prompt.shape[1] - window
    full = generate_full(model, prompt, 4, None)
    shared = SharedPrefillAttentionRankQwen(
        model, window=window, kernel=1, pyramid_beta=4)
    snapshot = shared.prefill(prompt)
    assert shared.decode_ratio(snapshot, 1.0, 4, None).token_ids == full.token_ids
    for ratio in (.10, .05, .01, .005, .001):
        expected_prefix = pyramid_historical_counts(prefix, 4, ratio, 4)
        result = shared.decode_ratio(snapshot, ratio, 4, None)
        assert result.layer_counts_prefill == [count + window
                                               for count in expected_prefix]
        target = int((Decimal(str(ratio)) * prefix * 3)
                     .to_integral_value(rounding=ROUND_CEILING))
        assert sum(expected_prefix[1:]) == target
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                assert selected[0].all()
                assert selected[:, -window:].all()
                assert selected.shape == (4, prompt.shape[1])
                assert selected[:, :prefix].sum(axis=1).tolist() == expected_prefix
                assert int(trace["pooling_kernel"]) == 1
    print("PASS: five exact pyramid budgets, full layer 0, protected window, trace")


if __name__ == "__main__":
    main()
