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
        base, extra = divmod(budget, 4)
        assert selected.sum(dim=1).tolist() == [
            base + (head < extra) for head in range(4)]
        for head in range(4):
            kept = torch.nonzero(selected[head], as_tuple=False).flatten().tolist()
            skipped = torch.nonzero(~selected[head], as_tuple=False).flatten().tolist()
            assert all((int(ranks[head, a]), -float(normalized[head, a])) <=
                       (int(ranks[head, b]), -float(normalized[head, b]))
                       for a in kept for b in skipped)

    # Equal percentiles choose the higher raw score at each position.
    tied_percentiles = torch.tensor([[10., 20., 30.], [1., 2., 3.]])
    selected, _, ranks = select_progressive_cross_head(tied_percentiles, 0.5)
    assert ranks[0].tolist() == [0, 0, 0]
    assert selected.tolist() == [[False, True, True], [False, False, True]]
    # Equal raw scores may choose either head; the implementation uses head 0.
    _, _, ranks = select_progressive_cross_head(torch.ones((2, 3)), 0.5)
    assert ranks[0].tolist() == [0, 0, 0]
    # Head A has three Rank 1 candidates; B has one. Each fills its own K=2.
    uneven = torch.tensor([[100., 90., 80., 70.], [1., 3., 2., 4.]])
    selected, _, ranks = select_progressive_cross_head(uneven, 0.5)
    assert ranks[0].tolist() == [0, 0, 0, 1]
    assert ranks[1].tolist() == [1, 1, 1, 0]
    assert selected.tolist() == [[True, True, False, False],
                                 [False, True, False, True]]
    # With an odd total budget, the first head gets the extra slot.
    selected, _, _ = select_progressive_cross_head(uneven, 0.375)
    assert selected.sum(dim=1).tolist() == [2, 1]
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
        historical = math.floor(ratio * 2 * width)
        expected = 2 * 3 + historical
        assert all(sum(counts) == expected for counts in result.head_counts_prefill)
        assert all(counts == [3 + historical // 2 + historical % 2,
                              3 + historical // 2]
                   for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                ranks = trace["prefill_cross_head_rank"]
                assert selected[:, :, -3:].all()
                assert (ranks[:, :, -3:] == -1).all()
                assert np.array_equal(trace["stage1_candidates"], selected)
                assert str(trace["selection_scope"]) == "per_head_progressive_cross_head_rank"
                assert str(trace["normalization"]) == "percentile"


if __name__ == "__main__":
    check_selector()
    check_shared_prefill()
    print("PASS: per-head rank priority, percentile selection, exact budgets, protected window, full cache")
