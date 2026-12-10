#!/usr/bin/env python3
"""CPU checks for the paired max-pool and similarity-aware SnapKV rules."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from representation_kv.similarity_snapkv import (
    max_pool_with_anchors, similarity_aware_max_pool,
)
from representation_kv.snapkv import SnapKVCache


def main():
    scores = torch.tensor([[0.1, 0.2, 0.9, 0.3, 0.1],
                           [0.1, 0.2, 0.9, 0.3, 0.1]])
    values = torch.tensor([
        [
            [[1., 0.], [0., 1.], [1., 0.], [1., 0.], [0., 1.], [0., 0.]],
            [[0., 1.], [1., 0.], [0., 1.], [0., 1.], [1., 0.], [0., 0.]],
        ]
    ])
    pooled, anchors = max_pool_with_anchors(scores)
    assert torch.allclose(pooled, torch.full_like(scores, 0.9))
    assert anchors.tolist() == [[2] * 5, [2] * 5]
    aware, aware_anchors, excluded = similarity_aware_max_pool(
        scores, values, threshold=0.65)
    assert torch.equal(aware_anchors, anchors)
    assert excluded.tolist() == [[True, False, False, True, False]] * 2
    assert torch.isneginf(aware[:, [0, 3]]).all()
    assert torch.allclose(aware[:, [1, 2, 4]],
                          torch.full((2, 3), 0.9))

    # At a four-of-five quota, one excluded entry is refilled by attention
    # score; without a fallback, tied -inf scores would select arbitrarily.
    cache = SnapKVCache(1, ratio=0.8, window=1, kernel=5,
                        pooling_method="similarity_aware_max")
    cache.start_prefill(6)
    cache.store_prefill_scores(0, aware, values, values,
                               fallback_scores=pooled)
    assert cache.prefill_selected[0].sum(dim=1).tolist() == [5, 5]
    assert cache.fallback_trace[0].sum(dim=1).tolist() == [1, 1]
    assert cache.prefill_selected[0][:, 5].all()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.npz"
        cache.save_trace(path)
        with np.load(path) as trace:
            assert str(trace["pooling_method"]) == "similarity_aware_max"
            assert trace["prefill_fallback_selected"].sum() == 2
            assert np.isneginf(trace["prefill_scores"][:, :, [0, 3]]).all()
    print("PASS: centered anchors, per-head cosine rule, fixed budget, and fallback trace")


if __name__ == "__main__":
    main()
