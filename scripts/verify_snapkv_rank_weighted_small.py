#!/usr/bin/env python3
"""CPU checks for rank-weighted cross-head fusion and shared prefill."""

from dataclasses import replace
import math
from pathlib import Path
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.snapkv_cross_head_fusion import rank_weighted_snapkv_scores


def check_rank_scores():
    raw = torch.tensor([
        [4., 0., 1., 2., 3.],
        [1., 0., 2., 3., 4.],
        [3., 0., 1., 2., 4.],
        [2., 0., 1., 3., 4.],
        [0., 1., 2., 3., 4.],
    ])
    fused, pooled_pct, raw_pct, cross_head, ranks = rank_weighted_snapkv_scores(
        raw, 5, 0.5)
    assert ranks[:, 0].tolist() == [1, 4, 2, 3, 5]
    assert torch.allclose(raw_pct[:, 0], torch.tensor([1., 0.25, 0.75, 0.5, 0.]))
    assert torch.allclose(cross_head[:, 0], torch.tensor([1., 0.1, 0.6, 0.3, 0.]))
    assert torch.allclose(fused, 0.5 * pooled_pct + 0.5 * cross_head)
    for alpha in (0.2, 0.5, 0.8, 1.0):
        actual = rank_weighted_snapkv_scores(raw, 5, alpha)[0]
        assert torch.allclose(actual, (1 - alpha) * pooled_pct + alpha * cross_head)

    # The runner's two-head case gives second rank half weight, not zero.
    two = torch.tensor([[4., 0., 1., 2., 3.], [3., 0., 1., 2., 4.]])
    _, _, two_pct, two_cross, two_rank = rank_weighted_snapkv_scores(two)
    assert two_rank[:, 0].tolist() == [1, 2]
    assert torch.allclose(two_cross[:, 0], torch.tensor([1., 0.375]))
    assert torch.allclose(two_cross[:, 0],
                          two_pct[:, 0] * torch.tensor([1., 0.5]))

    percentile_tie = torch.tensor([[0., 1., 2.], [10., 11., 12.]])
    assert rank_weighted_snapkv_scores(percentile_tie)[-1][:, 2].tolist() == [2, 1]
    exact_tie = torch.tensor([[0., 1., 2.], [0., 1., 2.]])
    assert rank_weighted_snapkv_scores(exact_tie)[-1][:, 2].tolist() == [1, 2]
    try:
        rank_weighted_snapkv_scores(two, alpha=1.1)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid alpha was accepted")


def check_shared_prefill():
    torch.manual_seed(539)
    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.config._attn_implementation = "sdpa"
    prompt = torch.randint(0, 128, (1, 45))
    prefiller = SharedPrefillSnapKVQwen(model, "snapkv_no_pool", window=3,
                                       snapkv_kernel=1)
    decoder = SharedPrefillSnapKVQwen(model, "snapkv_fused", window=3,
                                     snapkv_kernel=5)
    snapshot = prefiller.prefill(prompt)
    fused_snapshots = [replace(snapshot, scores=[
        rank_weighted_snapkv_scores(scores, 5, alpha)[0]
        for scores in snapshot.scores]) for alpha in (0.2, 0.5, 0.8, 1.0)]
    historical = prompt.shape[1] - 3
    for ratio in (0.30, 0.20, 0.10, 0.05, 0.01):
        expected = math.ceil(ratio * historical) + 3
        for fused in fused_snapshots:
            result = decoder.decode_ratio(fused, ratio, 4, None)
            assert result.layer_counts_prefill == [expected] * config.num_hidden_layers
            assert len(result.token_ids) > 0
            for mask in decoder.cache.prefill_selected:
                assert mask.sum(dim=1).tolist() == [expected, expected]
                assert mask[:, -3:].all()


if __name__ == "__main__":
    check_rank_scores()
    check_shared_prefill()
    print("PASS: rank weights, ties, four alphas, per-head budgets, recent window")
