#!/usr/bin/env python3
"""CPU checks for GQA SnapKV selection and full-cache equivalence."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from representation_kv.qwen import generate_full
from representation_kv.snapkv import snapkv_scores
from representation_kv.snapkv_qwen import SnapKVQwen


def main():
    query = torch.zeros(1, 4, 6, 2)
    key = torch.zeros(1, 2, 6, 2)
    query[:, :2, -2:, 0] = 1
    query[:, 2:, -2:, 1] = 1
    key[:, 0, 0, 0] = 8
    key[:, 1, 2, 1] = 8
    scores = snapkv_scores(query, key, window=2, kernel=1, scale=1,
                           groups=2)
    assert scores.shape == (2, 4)
    assert scores.argmax(dim=1).tolist() == [0, 2]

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
    exact = SnapKVQwen(model, 1.0, window=3).generate(prompt, 5, None)
    assert full.token_ids == exact.token_ids
    assert exact.layer_counts_prefill == [13] * 4
    assert exact.layer_counts_final == [17] * 4

    compressed = SnapKVQwen(model, 0.5, window=3)
    result = compressed.generate(prompt, 5, None)
    assert result.layer_counts_prefill == [8] * 4
    assert result.layer_counts_final == [12] * 4
    assert result.kv_bytes_prefill < full.kv_bytes_prefill
    with TemporaryDirectory() as folder:
        trace_path = Path(folder) / "trace.npz"
        compressed.cache.save_trace(trace_path)
        with np.load(trace_path) as trace:
            selected = trace["prefill_selected"]
            assert selected.shape == (4, 2, 13)
            assert (selected.sum(axis=-1) == 8).all()
            assert selected[:, :, -3:].all()
            assert trace["decode_selected"].all()
            assert int(trace["pooling_kernel"]) == 5
    print("PASS: GQA selection, full-cache match, per-layer Top-K, and decode append")


if __name__ == "__main__":
    main()
