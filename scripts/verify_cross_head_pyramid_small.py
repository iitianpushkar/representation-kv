#!/usr/bin/env python3
"""CPU checks for direct cross-head selection with PyramidKV layer budgets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.pyramid_budget import pyramid_all_layer_counts
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def main(beta: float):
    expected_example = {
        2.0: [15, 14, 12, 11, 9, 8, 6, 5],
        4.0: [18, 15, 13, 11, 9, 7, 5, 2],
    }
    if beta in expected_example:
        assert pyramid_all_layer_counts(1000, 8, .01, beta) == expected_example[beta]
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
    shared = SharedPrefillSnapKVQwen(
        model, "cross_head_pyramid", window=window, pyramid_beta=beta)
    snapshot = shared.prefill(prompt)
    assert snapshot.stage1_masks is None
    assert shared.decode_ratio(snapshot, 1.0, 4, None).token_ids == full.token_ids
    for ratio in (.10, .05, .01):
        budgets = pyramid_all_layer_counts(prefix, 4, ratio, beta)
        result = shared.decode_ratio(snapshot, ratio, 4, None)
        assert result.layer_counts_prefill == [budget + window
                                               for budget in budgets]
        assert [sum(heads) for heads in result.head_counts_prefill] == [
            2 * (budget + window) for budget in budgets]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                assert trace["cross_layer_stage1"].all()
                assert np.array_equal(trace["stage1_candidates"], selected)
                assert selected[:, :, -window:].all()
                assert selected[:, :, :prefix].sum(axis=(1, 2)).tolist() == [
                    2 * budget for budget in budgets]
                assert int(trace["pooling_kernel"]) == 1
    print(f"PASS: beta={beta:g}, three pyramid budgets, direct cross-head masks, full-cache match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pyramid-beta", type=float, default=4.0)
    main(parser.parse_args().pyramid_beta)
