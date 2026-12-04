"""KVPress presses used by HAPC.

PrecomputedScorePress : compresses the context with scores computed outside the
    model (HAPC, SnapKV-last-N, first-query reuse, attention oracle). The press
    just looks up the score row for the current layer; KVPress keeps the top-k.
CapturePress : runs another scorer press (e.g. Expected Attention) during
    prefill only to record its scores, without compressing. Used for the prior.
MaskPress : applies a precomputed per-head keep-mask with UNEVEN budgets per head
    (e.g. KVzip's global allocation), using KVPress's head-wise masking (masked_key_indices).
KVzipCapturePress : runs KVzip's context-reconstruction scoring and records its
    scores (layers, kv_heads, context_len) without compressing. Used for the KVzip prior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn

from kvpress.presses.base_press import BasePress
from .gemma import KVzipAnyPress, compressible_layers
from kvpress.presses.scorer_press import ScorerPress


def _row_map(model) -> dict:
    """layer_idx -> row of a (compressible layers, kv_heads, ctx) array. Identity except for Gemma-3."""
    return {li: r for r, li in enumerate(compressible_layers(model))}


@dataclass
class PrecomputedScorePress(ScorerPress):
    """scores: tensor (layers, kv_heads, context_len); higher = keep."""

    compression_ratio: float = 0.0
    scores: Optional[torch.Tensor] = None
    _rows: dict = field(default_factory=dict)

    def post_init_from_model(self, model):
        super().post_init_from_model(model)
        self._rows = _row_map(model)

    def score(self, module: nn.Module, hidden_states, keys, values, attentions, kwargs) -> torch.Tensor:
        if self.scores is None:
            raise ValueError("PrecomputedScorePress needs scores")
        s = self.scores[self._rows.get(module.layer_idx, module.layer_idx)]
        if s.shape != keys.shape[1:3]:
            raise ValueError(f"score shape {tuple(s.shape)} does not match cache {tuple(keys.shape[1:3])}")
        return s.to(device=keys.device, dtype=torch.float32).unsqueeze(0).expand(keys.shape[0], -1, -1)


@dataclass
class CapturePress(BasePress):
    """Record `inner.score(...)` per layer during prefill; leave the cache untouched."""

    inner: Optional[ScorerPress] = None
    captured: dict = field(default_factory=dict)

    def post_init_from_model(self, model):
        if self.inner is not None:
            self.inner.post_init_from_model(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        s = self.inner.score(module, hidden_states, keys, values, attentions, kwargs)
        self.captured[module.layer_idx] = s[0].detach().float().cpu()
        return keys, values

    def stacked(self) -> torch.Tensor:
        return torch.stack([self.captured[i] for i in sorted(self.captured)])


@dataclass
class KVzipCapturePress(KVzipAnyPress):
    """KVzip scoring only: keep a copy of KVzip's per-token scores and skip its compression.

    compression_ratio must be > 0 so that KVzip runs its scoring passes; the value itself is unused.
    KVzip trims its reconstruction tokens from the cache, so the cache ends up uncompressed.
    """

    compression_ratio: float = 0.5
    captured: Optional[torch.Tensor] = None

    def compress_post(self, model):
        # score_val: (layers, batch=1, kv_heads, context_len); context tokens before the chat prefix stay 0.
        # Only the compressible layers are kept (all layers, except Gemma-3's sliding-window layers).
        rows = compressible_layers(model)
        self.captured = self.score_val[rows, 0].detach().float().cpu().clone()


@dataclass
class MaskPress(BasePress):
    """keep_mask: bool tensor (layers, kv_heads, context_len); False entries are masked out for the question and answer.

    Uses the same head-wise masking as KVPress's AdaKV/KVzip presses, so heads may keep different numbers of tokens.
    """

    keep_mask: Optional[torch.Tensor] = None
    _rows: dict = field(default_factory=dict)

    def post_init_from_model(self, model):
        super().post_init_from_model(model)
        self._rows = _row_map(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.keep_mask is None:
            raise ValueError("MaskPress needs keep_mask")
        m = self.keep_mask[self._rows.get(module.layer_idx, module.layer_idx)]
        if tuple(m.shape) != tuple(keys.shape[1:3]):
            raise ValueError(f"mask shape {tuple(m.shape)} does not match cache {tuple(keys.shape[1:3])}")
        drop = (~m.bool()).nonzero(as_tuple=False).cpu()
        bsz = keys.shape[0]
        module.masked_key_indices = (torch.arange(bsz).repeat_interleave(len(drop)),
                                     drop[:, 0].repeat(bsz), drop[:, 1].repeat(bsz))
        return keys, values
