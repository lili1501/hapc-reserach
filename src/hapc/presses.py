"""KVPress presses used by HAPC.

PrecomputedScorePress : compresses the context with scores computed outside the
    model (HAPC, SnapKV-last-N, first-query reuse, attention oracle). The press
    just looks up the score row for the current layer; KVPress keeps the top-k.
CapturePress : runs another scorer press (e.g. Expected Attention) during
    prefill only to record its scores, without compressing. Used for the prior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn

from kvpress.presses.base_press import BasePress
from kvpress.presses.scorer_press import ScorerPress


@dataclass
class PrecomputedScorePress(ScorerPress):
    """scores: tensor (layers, kv_heads, context_len); higher = keep."""

    compression_ratio: float = 0.0
    scores: Optional[torch.Tensor] = None

    def score(self, module: nn.Module, hidden_states, keys, values, attentions, kwargs) -> torch.Tensor:
        if self.scores is None:
            raise ValueError("PrecomputedScorePress needs scores")
        s = self.scores[module.layer_idx]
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
