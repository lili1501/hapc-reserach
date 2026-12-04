"""Collect how much attention a question puts on each prefix (context) token.

Works with fast attention kernels (sdpa / FlashAttention), which do not return
attention weights: a forward hook recomputes softmax(QK^T) only for the short
question segment against the cached keys, the same trick SnapKV uses for its
observation window. Cost: one small (question_len x prefix_len) matrix product
per layer and head.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import nn
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from kvpress.utils import get_prerope_query_states

from .gemma import compressible_layers, language_model


def scaled_logits(module, qk: torch.Tensor) -> torch.Tensor:
    """q.k divided by the attention scale. Llama/Mistral: exactly the original `/ sqrt(head_dim)` (bit-identical
    to all earlier runs). Gemma-3 sets its own scale (query_pre_attn_scalar ** -0.5), so use module.scaling."""
    if hasattr(module, "is_sliding"):
        return qk * module.scaling
    return qk / math.sqrt(module.head_dim)


@contextmanager
def _attention_hooks(model, context_len: int, store: dict, last_n: int | None = None):
    """last_n: average only over the last `last_n` tokens of the segment (e.g. the answer tokens); None = all."""

    def hook(module: nn.Module, args, kwargs, output):
        hidden = kwargs["hidden_states"]  # (b, q, d): question tokens only
        cache = kwargs["past_key_values"]
        keys = cache.layers[module.layer_idx].keys  # (b, kv, ctx + q, hd), already updated
        b, q_len, _ = hidden.shape
        n_heads = module.config.num_attention_heads
        n_kv = keys.shape[1]
        groups = n_heads // n_kv

        q = get_prerope_query_states(module, hidden)  # (b, h, q, hd)
        cos, sin = kwargs["position_embeddings"]
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        k = repeat_kv(keys, groups)
        logits = scaled_logits(module, torch.matmul(q, k.transpose(2, 3)))
        k_len = k.shape[2]
        # question token t may see the whole context and question tokens <= t
        mask = torch.full((q_len, k_len), float("-inf"), device=logits.device)
        mask = torch.triu(mask, diagonal=k_len - q_len + 1)
        attn = torch.softmax(logits.float() + mask, dim=-1)[..., :context_len]  # (b, h, q, ctx)
        if last_n is not None and 0 < last_n < q_len:
            attn = attn[:, :, -last_n:]
        attn = attn.mean(dim=2)  # average over the selected tokens
        attn = attn.view(b, n_kv, groups, context_len).mean(dim=2)  # average within each KV group
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        store[module.layer_idx] = attn[0].detach().cpu()
        return output

    layers = language_model(model).layers   # Gemma-3: full-attention layers only (sliding layers are not compressed)
    handles = [layers[i].self_attn.register_forward_hook(hook, with_kwargs=True) for i in compressible_layers(model)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def crop_cache(cache, length: int) -> None:
    """Drop everything after `length` tokens from every layer (undo a question pass)."""
    for layer in cache.layers:
        layer.keys = layer.keys[:, :, :length]
        layer.values = layer.values[:, :, :length]


@torch.no_grad()
def question_attention(model, cache, question_ids: torch.Tensor, context_len: int) -> torch.Tensor:
    """Run one question over a full (uncompressed) context cache.

    Returns a (layers, kv_heads, context_len) float tensor; each row sums to 1.
    The cache is restored to the context only afterwards.
    """
    assert cache.get_seq_length() == context_len, "cache must hold exactly the context"
    store: dict[int, torch.Tensor] = {}
    position_ids = torch.arange(context_len, context_len + question_ids.shape[1], device=model.device).unsqueeze(0)
    with _attention_hooks(model, context_len, store):
        model.model(input_ids=question_ids.to(model.device), past_key_values=cache, position_ids=position_ids)
    crop_cache(cache, context_len)
    return torch.stack([store[i] for i in sorted(store)])


@torch.no_grad()
def answer_attention(model, cache, question_ids: torch.Tensor, answer_ids: torch.Tensor, context_len: int,
                     answer_only: bool = True) -> torch.Tensor:
    """Attention of a past request's ANSWER tokens (or question + answer) on the context.

    The question and the model's own answer are run as one segment over the full context cache; with
    answer_only=True only the answer tokens are averaged, which points at the evidence the answer used.
    Returns (layers, kv_heads, context_len); each row sums to 1. The cache is restored afterwards.
    """
    assert cache.get_seq_length() == context_len, "cache must hold exactly the context"
    ids = torch.cat([question_ids, answer_ids.to(question_ids.device)], dim=1)
    store: dict[int, torch.Tensor] = {}
    position_ids = torch.arange(context_len, context_len + ids.shape[1], device=model.device).unsqueeze(0)
    n = answer_ids.shape[1] if answer_only else None
    with _attention_hooks(model, context_len, store, last_n=n):
        model.model(input_ids=ids.to(model.device), past_key_values=cache, position_ids=position_ids)
    crop_cache(cache, context_len)
    return torch.stack([store[i] for i in sorted(store)])
