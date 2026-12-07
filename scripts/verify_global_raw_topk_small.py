#!/usr/bin/env python3
"""CPU checks for one raw-score KV-entry budget per layer."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.cross_head_snapkv import select_global_raw_topk
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def main():
    scores = torch.tensor([[0.9, 0.4, 0.1, 0.0],
                           [0.8, 0.7, 0.2, 0.0]])
    selected = select_global_raw_topk(scores, 0.25)
    assert selected.tolist() == [[True, False, False, False],
                                 [True, False, False, False]]
    concentrated = torch.tensor([[9., 8., 1., 0.], [2., 1., 0., 0.]])
    assert select_global_raw_topk(concentrated, 0.25).tolist() == [
        [True, True, False, False], [False, False, False, False]]
    assert int(select_global_raw_topk(scores, 0.5).sum()) == 4
    assert int(select_global_raw_topk(scores, 0.3).sum()) == 4
    assert select_global_raw_topk(scores, 1.0).all()
    assert select_global_raw_topk(scores[:, :0], 0.5).shape == (2, 0)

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
    shared = SharedPrefillSnapKVQwen(model, "global_raw_topk", window=3)
    snapshot = shared.prefill(prompt)
    assert shared.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids
    for ratio in (0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01):
        result = shared.decode_ratio(snapshot, ratio, 5, None)
        expected = 2 * (3 + int(np.ceil(ratio * (prompt.shape[1] - 3))))
        assert all(sum(counts) == expected for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                assert np.array_equal(trace["stage1_candidates"],
                                      trace["prefill_selected"])
                assert trace["prefill_selected"][:, :, -3:].all()
                assert str(trace["selection_scope"]) == "global_raw_head_token_topk"
    print("PASS: global raw Top-K, exact layer budgets, full-cache match, shared prefill")


if __name__ == "__main__":
    main()
