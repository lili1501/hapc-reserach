"""Gemma-3 support.

Gemma-3 mixes two kinds of attention layers: most layers are sliding-window layers that only look at the
last `sliding_window` tokens, and every sixth layer is a full-attention layer that looks at the whole context.
We follow the KVzip authors (github.com/snu-mllab/KVzip, attention/kvcache.py) and KVPress (BasePress skips
sliding layers for Gemma-3): only the full-attention layers are scored and compressed; the sliding-window
layers are left untouched.

With a config-less DynamicCache (what KVPress and this code use), Gemma-3 stores the whole context in every
layer and applies the sliding window through the attention mask only, so cropping the cache after a probe or a
question restores every layer exactly. (Checked: outputs match a sliding-window cache to 2.5e-7.)

For every other model, `compressible_layers` returns all layers and `KVzipAnyPress` behaves exactly like
KVPress's KVzipPress, so earlier results are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
from typing import Generator

import torch
from torch import nn
from transformers import AutoTokenizer, DynamicCache, PreTrainedModel
from transformers.models.llama.modeling_llama import rotate_half

from kvpress.presses.kvzip_press import KVzipPress
from kvpress.utils import get_prerope_query_states


def _patch_gemma3_rotary():
    """KVPress's Expected Attention (and CAP) call `module.rotary_emb(x, position_ids)` without a layer type.
    Gemma-3's rotary embedding (transformers 5.x) needs one. KVPress only compresses Gemma-3's full-attention
    layers, so the missing layer type is "full_attention". Gemma-3 itself always passes the layer type."""
    try:
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
    except ImportError:
        return
    if getattr(Gemma3RotaryEmbedding, "_hapc_patched", False):
        return
    orig = Gemma3RotaryEmbedding.forward

    def forward(self, x, position_ids, layer_type=None):
        return orig(self, x, position_ids, layer_type or "full_attention")

    Gemma3RotaryEmbedding.forward = forward
    Gemma3RotaryEmbedding._hapc_patched = True


_patch_gemma3_rotary()


def language_model(model):
    """The decoder stack (Gemma-3's multimodal wrapper keeps it under model.model.language_model)."""
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def is_hybrid(model) -> bool:
    """True for models with sliding-window layers mixed in (Gemma-3)."""
    return any(getattr(layer.self_attn, "is_sliding", False) for layer in language_model(model).layers)


def compressible_layers(model) -> list[int]:
    """Indices of the layers that are scored and compressed (all layers, except Gemma-3's sliding ones)."""
    return [i for i, layer in enumerate(language_model(model).layers)
            if not getattr(layer.self_attn, "is_sliding", False)]


class HybridFullCache(DynamicCache):
    """DynamicCache that stores the whole context in every layer (so cropping restores it exactly), but reports
    each layer's real type. Gemma-3 sizes its full-attention mask from the first non-sliding layer of the cache;
    with a plain DynamicCache every layer reports "not sliding", so after KVPress shortens the full-attention
    layers the mask would be sized from a sliding layer and no longer match the keys."""

    def __init__(self, sliding_flags):
        super().__init__()
        self._sliding_flags = list(sliding_flags)

    @property
    def is_sliding(self):
        return list(self._sliding_flags)


def make_cache(model):
    """The cache to prefill a context into: plain DynamicCache, or HybridFullCache for Gemma-3."""
    if not is_hybrid(model):
        return DynamicCache()
    return HybridFullCache([getattr(l.self_attn, "is_sliding", False) for l in language_model(model).layers])


def crop_all(cache, length: int) -> None:
    for layer in cache.layers:
        layer.keys = layer.keys[:, :, :length]
        layer.values = layer.values[:, :, :length]


@dataclass
class KVzipAnyPress(KVzipPress):
    """KVPress's KVzipPress, extended to Gemma-3 (full-attention layers only).

    Non-Gemma models take the unchanged KVzipPress code path.
    """

    @contextmanager
    def __call__(self, model: PreTrainedModel) -> Generator:
        if not is_hybrid(model):
            with super().__call__(model):
                yield
            return
        self._layer_ids = compressible_layers(model)
        self.post_init_from_model(model)
        tokenizer = AutoTokenizer.from_pretrained(model.config.name_or_path)
        if tokenizer.chat_template is None:
            prefix_text, suffix_text = "", "\n"
        else:   # same suffix extraction as KVzipPress.__call__
            dummy_context = "dummy context"
            separator = "\n" + "#" * len(dummy_context)
            temp_context = tokenizer.apply_chat_template(
                [{"role": "user", "content": dummy_context + separator}], add_generation_prompt=True,
                tokenize=False, enable_thinking=False)
            context, suffix_text = temp_context.split(separator)
            prefix_text = context.split(dummy_context)[0]
        self.prefix_length = tokenizer.encode(prefix_text, return_tensors="pt", add_special_tokens=False).shape[-1]
        self._suffix_ids = tokenizer.encode(suffix_text, return_tensors="pt", add_special_tokens=False)

        original_forward = model.model.forward

        def wrapped_forward(model_self, *args, **kwargs):
            self._context_ids = kwargs["input_ids"]
            self._cache = kwargs["past_key_values"]
            return original_forward(*args, **kwargs)

        model.model.forward = MethodType(wrapped_forward, model.model)
        try:
            try:
                yield
            finally:
                model.model.forward = original_forward
            if self.compression_ratio > 0 and self._context_ids is not None:
                self._perform_kvzip_compression(model, tokenizer)
        finally:
            self._reset_internal_parameters()

    def prepare(self, model, tokenizer, prev_postfix_size=8):
        if not is_hybrid(model):
            return super().prepare(model, tokenizer, prev_postfix_size)
        # same as KVzipPress.prepare, but Gemma-3 keeps the sizes in its text config
        cfg = text_config(model)
        ctx_ids = self._context_ids[:, self.prefix_length:].to("cpu")
        self.score_val = torch.zeros((cfg.num_hidden_layers, 1, cfg.num_key_value_heads, self.context_length),
                                     dtype=model.dtype, device=model.device)
        pairs = []
        chunks = self._chunk_fn(ctx_ids, self.chunk_size)
        for i, a_ids in enumerate(chunks):
            if i == 0:
                q_ids = tokenizer.encode("\n\nRepeat the previous context exactly.", return_tensors="pt",
                                         add_special_tokens=False)
            else:
                q_ids = tokenizer.encode("\n\nRepeat the part of the previous context exactly, starting with",
                                         return_tensors="pt", add_special_tokens=False)
                q_ids = torch.cat([q_ids, chunks[i - 1][:, -prev_postfix_size:]], dim=1)
            pairs.append((a_ids, torch.cat([q_ids, self._suffix_ids, a_ids], dim=1)))
        return pairs

    def _perform_kvzip_compression(self, model, tokenizer):
        if not is_hybrid(model):
            return super()._perform_kvzip_compression(model, tokenizer)
        self.context_length = self._context_ids.shape[1]
        pairs = self.prepare(model, tokenizer)
        layers = language_model(model).layers
        hooks = [layers[i].self_attn.register_forward_hook(self.forward_hook, with_kwargs=True)
                 for i in self._layer_ids]
        try:
            self.start_idx = self.prefix_length
            for prefill_ids, repeat_ids in pairs:
                self.end_idx = self.start_idx + prefill_ids.shape[1]
                model.model(input_ids=repeat_ids.to(model.device), past_key_values=self._cache)
                # sliding layers are not hooked: drop the reconstruction tokens from them too
                crop_all(self._cache, self.context_length)
                self.start_idx = self.end_idx
        finally:
            for h in hooks:
                h.remove()
        self.compress_post(model)

    def _compute_cross_attention(self, module: nn.Module, hidden_states, keys, kwargs):
        if not hasattr(module, "is_sliding"):   # Llama / Mistral attention: unchanged KVzipPress code
            return super()._compute_cross_attention(module, hidden_states, keys, kwargs)
        # Gemma-3 full-attention layer: same as KVzipPress, but with the module's own attention scale
        bsz, q_len, _ = hidden_states.shape
        n_kv = module.config.num_key_value_heads
        groups = module.config.num_attention_heads // n_kv
        queries = get_prerope_query_states(module, hidden_states)
        cos, sin = kwargs["position_embeddings"]
        queries = (queries * cos.unsqueeze(1)) + (rotate_half(queries) * sin.unsqueeze(1))
        queries = queries.view(bsz, n_kv, groups, q_len, module.head_dim)
        sink = min(self.n_sink, self.start_idx)
        keys = torch.cat([keys[:, :, :sink], keys[:, :, self.start_idx: self.end_idx], keys[:, :, -q_len:]], dim=2)
        keys = keys.unsqueeze(2).transpose(-2, -1).contiguous()
        attn = torch.matmul(queries, keys) * module.scaling
        self._mask_causal(attn, q_len)
        return nn.functional.softmax(attn, dim=-1)

    def compress_post(self, model):
        if not is_hybrid(model):
            return super().compress_post(model)
        if self.compression_ratio <= 0:
            return
        sv = self.score_val[self._layer_ids]                     # (compressible layers, 1, kv, ctx)
        sv[..., : self.n_sink] = sv.amax() + 1.0
        n_layer, bsz, n_kv, ctx_len = sv.shape
        if self.layerwise:
            nl = int(bsz * n_kv * ctx_len * self.compression_ratio)
            n_pruned_layers = nl * torch.ones(n_layer, device=sv.device, dtype=torch.int)
        else:
            n_pruned = int(sv.numel() * self.compression_ratio)
            idx = torch.topk(-sv.reshape(-1), n_pruned).indices
            n_pruned_layers = torch.bincount(idx // (bsz * n_kv * ctx_len), minlength=n_layer).int()
        layers = language_model(model).layers
        for row, li in enumerate(self._layer_ids):
            module = layers[li].self_attn
            n_p = n_pruned_layers[row].cpu()
            ind = torch.topk(-sv[row].reshape(bsz, -1), n_p, dim=1).indices.flatten().cpu()
            module.masked_key_indices = (torch.arange(bsz).repeat_interleave(n_p), ind // ctx_len, ind % ctx_len)
