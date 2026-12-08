#!/usr/bin/env python3
"""CPU checks for progressive cross-head rank selection and cache decoding."""

from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.cross_head_snapkv import select_progressive_cross_head
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen


def check_selector():
    scores = torch.tensor([
        [10., 9., 1., 0., 3.],
        [8., 7., 6., 5., 2.],
        [4., 3., 8., 7., 1.],
        [2., 1., 4., 3., 9.],
    ])
    for ratio in (0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.0):
        selected, normalized, ranks = select_progressive_cross_head(scores, ratio)
        budget = math.floor(ratio * scores.numel())
        assert int(selected.sum()) == budget
        assert normalized.shape == scores.shape
        assert torch.equal(ranks.sort(dim=0).values,
                           torch.arange(4)[:, None].expand(4, 5))
        complete, _ = divmod(budget, 5)
        assert selected[ranks < complete].all()
        assert not selected[ranks > complete].any()
        if complete == 0:
            assert (selected.sum(dim=0) <= 1).all()

    # Equal percentiles choose the higher raw score at each position.
    tied_percentiles = torch.tensor([[10., 20., 30.], [1., 2., 3.]])
    selected, _, ranks = select_progressive_cross_head(tied_percentiles, 0.5)
    assert ranks[0].tolist() == [0, 0, 0]
    assert selected[0].all() and not selected[1].any()
    # Equal raw scores may choose either head; the implementation uses head 0.
    _, _, ranks = select_progressive_cross_head(torch.ones((2, 3)), 0.5)
    assert ranks[0].tolist() == [0, 0, 0]
    # Below Rank 1, head 0 has two candidates and receives the odd slot.
    quota_scores = torch.tensor([[10., 9., 1., 0.], [8., 7., 6., 5.]])
    selected, _, ranks = select_progressive_cross_head(quota_scores, 0.375)
    assert int(selected.sum()) == 3
    assert selected[0].tolist() == [True, True, False, False]
    assert selected[1].tolist() == [False, False, True, False]
    assert selected[ranks > 0].sum() == 0
    # After a complete Rank 1, the remaining quota picks raw-score leaders.
    selected, _, ranks = select_progressive_cross_head(quota_scores, 0.75)
    assert selected[ranks == 0].all()
    assert int(selected[ranks == 1].sum()) == 2
    try:
        select_progressive_cross_head(scores, 0.5, "unsupported")
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown normalization was accepted")


def check_shared_prefill():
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
    shared = SharedPrefillSnapKVQwen(model, "progressive_cross_head", window=3)
    snapshot = shared.prefill(prompt)
    assert shared.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids
    width = prompt.shape[1] - 3
    for ratio in (0.70, 0.50, 0.30, 0.20, 0.10, 0.05, 0.01):
        result = shared.decode_ratio(snapshot, ratio, 5, None)
        expected = 2 * 3 + math.floor(ratio * 2 * width)
        assert all(sum(counts) == expected for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                ranks = trace["prefill_cross_head_rank"]
                assert selected[:, :, -3:].all()
                assert (ranks[:, :, -3:] == -1).all()
                assert np.array_equal(trace["stage1_candidates"], selected)
                assert str(trace["selection_scope"]) == "progressive_cross_head_rank"
                assert str(trace["normalization"]) == "percentile"


if __name__ == "__main__":
    check_selector()
    check_shared_prefill()
    print("PASS: progressive rank coverage, ties, exact budgets, protected window, full cache")
