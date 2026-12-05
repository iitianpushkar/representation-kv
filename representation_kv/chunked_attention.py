"""Bound long causal prefill attention memory by splitting query rows."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


CHUNK_SIZE_ENV = "REPRESENTATION_KV_PREFILL_CHUNK_SIZE"
BACKEND_NAME = "representation_kv_chunked_sdpa"


def prefill_chunk_size() -> int:
    return int(os.environ.get(CHUNK_SIZE_ENV, "0"))


def chunked_sdpa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    *, scale: float, is_causal: bool, chunk_size: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact attention over full keys in bounded query blocks."""
    length = query.shape[-2]
    if chunk_size < 1 or length <= chunk_size or key.shape[-2] != length:
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=0.0, is_causal=is_causal, scale=scale,
        )

    key_positions = torch.arange(length, device=query.device)
    blocks = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        if attention_mask is None:
            mask = (key_positions[None, :] <=
                    torch.arange(start, end, device=query.device)[:, None]) if is_causal else None
        else:
            if is_causal:
                raise ValueError("Cannot combine an explicit mask with is_causal")
            mask = attention_mask[..., start:end, :]
        blocks.append(F.scaled_dot_product_attention(
            query[..., start:end, :], key, value, attn_mask=mask,
            dropout_p=0.0, is_causal=False, scale=scale,
        ))
    return torch.cat(blocks, dim=-2)


def qwen_chunked_attention_forward(
    module, query, key, value, attention_mask,
    dropout=0.0, scaling=None, is_causal=None, **kwargs,
):
    """Transformers Qwen attention backend for the full-cache baseline."""
    size = prefill_chunk_size()
    if (size < 1 or query.shape[-2] <= size or key.shape[-2] != query.shape[-2]
            or dropout != 0.0):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs,
        )
    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, :key.shape[-2]]
    if is_causal is None:
        is_causal = attention_mask is None and getattr(module, "is_causal", True)
    repeated_key = repeat_kv(key, module.num_key_value_groups)
    repeated_value = repeat_kv(value, module.num_key_value_groups)
    output = chunked_sdpa(
        query, repeated_key, repeated_value, scale=scaling,
        is_causal=is_causal, chunk_size=size, attention_mask=attention_mask,
    )
    return output.transpose(1, 2).contiguous(), None


def register_qwen_chunked_attention() -> str:
    """Keep Qwen's SDPA mask behavior while replacing its long prefill kernel."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    AttentionInterface.register(BACKEND_NAME, qwen_chunked_attention_forward)
    AttentionMaskInterface.register(BACKEND_NAME, sdpa_mask)
    return BACKEND_NAME
