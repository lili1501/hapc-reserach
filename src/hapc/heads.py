"""Retrieval-head scores (for the HeadKV baseline) and HeadKV's per-head budgets.

Retrieval score (after Wu et al., 2024, "Retrieval Head Mechanistically Explains Long-Context Factuality",
the signal HeadKV-R uses): a needle sentence is hidden in a long filler text and the model is asked to repeat
it. While the needle is copied (teacher-forced here), a head scores a hit at an output step when its highest
attention on the context lands on a needle token that equals the token being produced. Score = hits / steps,
averaged over trials; query heads are averaged within each KV group because the cache is pruned per KV head.

HeadKV budgets (Fu et al., ICLR 2025): every head keeps an equal base share and a pool is redistributed in
proportion to the normalised head scores; the total memory is unchanged.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from kvpress.utils import get_prerope_query_states

from .alloc import headkv_budgets  # noqa: F401  (re-exported)
from .attention import crop_cache, scaled_logits
from .gemma import compressible_layers, language_model


@contextmanager
def _copy_hooks(model, context_len: int, n_answer: int, context_ids: torch.Tensor, targets: torch.Tensor,
                needle: torch.Tensor, store: dict):
    """Per layer: (query heads,) hit counts over the n_answer steps that predict the answer tokens."""

    def hook(module: nn.Module, args, kwargs, output):
        hidden = kwargs["hidden_states"]                 # (1, seg, d)
        keys = kwargs["past_key_values"].layers[module.layer_idx].keys   # (1, kv, ctx + seg, hd)
        n_heads = module.config.num_attention_heads
        groups = n_heads // keys.shape[1]
        q = get_prerope_query_states(module, hidden)      # (1, h, seg, hd)
        cos, sin = kwargs["position_embeddings"]
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        seg = q.shape[2]
        q = q[:, :, seg - n_answer - 1: seg - 1]          # queries whose next token is answer token 0..n-1
        k = repeat_kv(keys[:, :, :context_len], groups)   # context keys only
        logits = scaled_logits(module, torch.matmul(q, k.transpose(2, 3)))   # (1, h, n, ctx)
        top = logits.argmax(dim=-1)[0]                    # (h, n) context position each head looks at most
        hit = needle[top] & (context_ids[top] == targets[None, :])
        store[module.layer_idx] = hit.float().sum(dim=-1).cpu()   # (h,)
        return output

    layers = language_model(model).layers   # Gemma-3: full-attention layers only
    handles = [layers[i].self_attn.register_forward_hook(hook, with_kwargs=True) for i in compressible_layers(model)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def copy_scores(model, cache, question_ids: torch.Tensor, answer_ids: torch.Tensor, context_ids: torch.Tensor,
                needle_mask: np.ndarray) -> np.ndarray:
    """Retrieval score of every (layer, kv_head) for one trial: share of answer steps that are copy hits."""
    context_len = context_ids.shape[1]
    assert cache.get_seq_length() == context_len, "cache must hold exactly the context"
    dev = model.device
    ids = torch.cat([question_ids, answer_ids.to(question_ids.device)], dim=1).to(dev)
    n = answer_ids.shape[1]
    store: dict[int, torch.Tensor] = {}
    pos = torch.arange(context_len, context_len + ids.shape[1], device=dev).unsqueeze(0)
    with _copy_hooks(model, context_len, n, context_ids[0].to(dev), answer_ids[0].to(dev),
                     torch.from_numpy(needle_mask).to(dev), store):
        model.model(input_ids=ids, past_key_values=cache, position_ids=pos)
    crop_cache(cache, context_len)
    hits = torch.stack([store[i] for i in sorted(store)])          # (layers, query heads)
    n_kv = cache.layers[0].keys.shape[1]
    return (hits.view(hits.shape[0], n_kv, -1).mean(-1) / n).numpy()   # (layers, kv_heads)
