#!/usr/bin/env python3
"""CPU checks for same-head neighborhood propagation and final KV selection."""

from pathlib import Path
from dataclasses import replace
import math
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.cross_head_snapkv import (
    select_progressive_cross_head_neighborhood,
)
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.similarity_snapkv import max_pool_with_anchors


def check_selector():
    scores = torch.tensor([[10., 0., 0., 0., 9.]])
    final, centers, _, _, propagated = select_progressive_cross_head_neighborhood(
        scores, 0.4, 3)
    assert centers.tolist() == [[True, False, False, False, True]]
    assert final.tolist() == [[True, True, False, False, False]]
    assert propagated[0, 0] == propagated[0, 1] == 1
    assert propagated[0, 3] == propagated[0, 4] == 0.75
    assert propagated[0, 2] == -float("inf")

    overlap = torch.tensor([[1., 10., 0., 9., 2.]])
    _, centers, _, _, propagated = select_progressive_cross_head_neighborhood(
        overlap, 0.4, 3)
    assert centers.tolist() == [[False, True, False, True, False]]
    assert propagated[0, 2] == 1  # The stronger of two covering centers.

    separate_heads = torch.tensor([[10., 0., 0., 0., 0.],
                                   [0., 0., 0., 0., 10.]])
    for width in (3, 5):
        final, centers, _, _, propagated = select_progressive_cross_head_neighborhood(
            separate_heads, 0.2, width)
        assert centers.sum(dim=1).tolist() == final.sum(dim=1).tolist() == [1, 1]
        assert torch.isfinite(propagated[0, 0])
        assert torch.isfinite(propagated[1, 4])
        if width == 3:
            assert not torch.isfinite(propagated[0, 4])
            assert not torch.isfinite(propagated[1, 0])
        else:
            assert torch.isfinite(propagated[0, 2])
            assert torch.isfinite(propagated[1, 2])
        for ratio in (0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.0):
            final, centers, _, _, propagated = select_progressive_cross_head_neighborhood(
                separate_heads, ratio, width)
            budget = math.floor(ratio * separate_heads.numel())
            assert int(final.sum()) == int(centers.sum()) == budget
            assert torch.equal(final.sum(dim=1), centers.sum(dim=1))
            assert not (final & ~torch.isfinite(propagated)).any()

    for length in (0, 1, 2):
        short = torch.arange(length, dtype=torch.float32).unsqueeze(0)
        final, centers, _, _, _ = select_progressive_cross_head_neighborhood(
            short, 1.0, 5)
        assert final.shape == centers.shape == short.shape
    try:
        select_progressive_cross_head_neighborhood(scores, 0.4, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("An even neighborhood width was accepted")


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
    shared = SharedPrefillSnapKVQwen(
        model, "progressive_cross_head_neighborhood", window=3,
        neighborhood_width=5)
    snapshot = shared.prefill(prompt)
    assert shared.decode_ratio(snapshot, 1.0, 5, None).token_ids == full.token_ids
    historical = prompt.shape[1] - 3
    for ratio in (0.70, 0.50, 0.30, 0.20, 0.10, 0.05, 0.01):
        result = shared.decode_ratio(snapshot, ratio, 5, None)
        budget = math.floor(ratio * 2 * historical)
        expected = [3 + budget // 2 + budget % 2, 3 + budget // 2]
        assert all(counts == expected for counts in result.head_counts_prefill)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            shared.cache.save_trace(path)
            with np.load(path) as trace:
                selected = trace["prefill_selected"]
                centers = trace["prefill_centers"]
                expanded = trace["prefill_expanded"]
                propagated = trace["prefill_propagated_percentile"]
                assert selected[:, :, -3:].all()
                assert not centers[:, :, -3:].any()
                assert not expanded[:, :, -3:].any()
                assert np.isnan(propagated[:, :, -3:]).all()
                assert not np.any(selected[:, :, :-3] & ~expanded[:, :, :-3])
                assert np.array_equal(centers[:, :, :-3].sum(axis=2),
                                      selected[:, :, :-3].sum(axis=2))
                assert str(trace["selection_scope"]) == (
                    "per_head_progressive_cross_head_neighborhood")
                assert int(trace["neighborhood_width"]) == 5


def check_four_head_pair():
    """Exercise the Qwen7B KV-head count and both decoders on one snapshot."""
    torch.manual_seed(456)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 45))
    full = generate_full(model, prompt, 4, None)
    cross = SharedPrefillSnapKVQwen(
        model, "progressive_cross_head_neighborhood", window=3,
        neighborhood_width=5)
    snapkv = SharedPrefillSnapKVQwen(model, "snapkv_maxpool", window=3,
                                    snapkv_kernel=5)
    snapshot = cross.prefill(prompt)
    assert cross.decode_ratio(snapshot, 1.0, 4, None).token_ids == full.token_ids
    pooled = replace(snapshot, scores=[max_pool_with_anchors(scores, 5)[0]
                                       for scores in snapshot.scores])
    for ratio in (0.30, 0.20, 0.10, 0.05, 0.01):
        cross_result = cross.decode_ratio(snapshot, ratio, 4, None)
        snap_result = snapkv.decode_ratio(pooled, ratio, 4, None)
        budget = math.floor(ratio * 4 * (prompt.shape[1] - 3))
        assert all(sum(counts) == 12 + budget
                   for counts in cross_result.head_counts_prefill)
        assert len(cross_result.token_ids) > 0
        assert len(snap_result.token_ids) > 0


if __name__ == "__main__":
    check_selector()
    check_shared_prefill()
    check_four_head_pair()
    print("PASS: neighborhood propagation, four-head pair, budgets, traces, full cache")
