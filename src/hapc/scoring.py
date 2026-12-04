"""History scoring: the core of HAPC, independent of any model library.

Shapes: every score/attention array has the prefix-token axis LAST, e.g.
(layers, kv_heads, n_tokens) for a real model or (n_tokens,) for a toy.

Notation (matches the blueprint report)
  a_n(i)   share of request n's attention on prefix token i (sums to 1 over i)
  s_n(i)   history score after n requests
  p(i)     prior score from a query-agnostic method (normalized to sum to 1)
  alpha_n  weight on the prior: n0 / (n0 + n)

Blends (how prior and history are put on a common scale before mixing)
  "linear" : both normalized to sum to 1 per row, then mixed (default)
  "rank"   : both converted to ranks scaled to [0, 1] per row, then mixed
             (insensitive to how peaked either distribution is)

Modes
  "decay"  : s_n = lam * s_{n-1} + (1 - lam) * a_n, divided by (1 - lam^n) so it
             stays on the same scale as a_n (bias correction; s_0 = 0).
  "window" : s_n = mean of the last N requests' a        (SnapKV-last-N baseline)
  "mean"   : s_n = mean of all requests' a               (no-decay ablation)
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


def normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (x.sum(axis=-1, keepdims=True) + eps)


def rank01(x: np.ndarray) -> np.ndarray:
    """Per-row ranks scaled to [0, 1] (largest value -> 1)."""
    x = np.asarray(x, dtype=np.float64)
    r = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float64)
    return r / max(x.shape[-1] - 1, 1)


def transform_prior(raw: np.ndarray, how: str = "shift") -> np.ndarray:
    """Turn raw query-agnostic scores (any sign/scale) into a prior that sums to 1 per row.

    shift   : subtract the row minimum, normalize            (default)
    rank    : ranks, normalized                              (ignores the scale entirely)
    softmax : softmax(raw / row std), normalized             (keeps relative gaps, bounded)
    """
    raw = np.asarray(raw, dtype=np.float64)
    if how == "shift":
        return normalize(raw - raw.min(axis=-1, keepdims=True))
    if how == "rank":
        return normalize(rank01(raw) + 1e-6)
    if how == "softmax":
        z = raw / (raw.std(axis=-1, keepdims=True) + 1e-12)
        z = np.exp(z - z.max(axis=-1, keepdims=True))
        return normalize(z)
    raise ValueError(f"unknown prior transform: {how}")


class HistoryScorer:
    def __init__(
        self,
        mode: str = "decay",
        lam: float = 0.9,
        window: int = 8,
        prior: Optional[np.ndarray] = None,
        n0: float = 10.0,
        blend: str = "linear",
    ):
        if mode not in {"decay", "window", "mean"}:
            raise ValueError(mode)
        if blend not in {"linear", "rank"}:
            raise ValueError(blend)
        self.blend = blend
        if not 0.0 <= lam < 1.0:
            raise ValueError("lam must be in [0, 1)")
        self.mode, self.lam, self.window, self.n0 = mode, lam, window, n0
        self.prior = None if prior is None else normalize(prior)
        self.n = 0
        self._s = None  # running decayed sum (decay mode)
        self._sum = None  # running sum (mean mode)
        self._recent = deque(maxlen=window)  # last N attentions (window mode)

    def update(self, attn: np.ndarray) -> None:
        a = normalize(attn)
        self.n += 1
        if self.mode == "decay":
            self._s = (1 - self.lam) * a if self._s is None else self.lam * self._s + (1 - self.lam) * a
        elif self.mode == "mean":
            self._sum = a.copy() if self._sum is None else self._sum + a
        else:
            self._recent.append(a)

    def history_score(self) -> Optional[np.ndarray]:
        if self.n == 0:
            return None
        if self.mode == "decay":
            return self._s / (1 - self.lam**self.n)
        if self.mode == "mean":
            return self._sum / self.n
        return np.mean(np.stack(self._recent), axis=0)

    def alpha(self) -> float:
        if self.prior is None:
            return 0.0
        return self.n0 / (self.n0 + self.n)

    def score(self) -> np.ndarray:
        s = self.history_score()
        if s is None:
            if self.prior is None:
                raise RuntimeError("no history and no prior: nothing to score")
            return self.prior.copy()
        if self.prior is None:
            return s
        a = self.alpha()
        if self.blend == "rank":
            return a * rank01(self.prior) + (1 - a) * rank01(s)
        return a * self.prior + (1 - a) * s


def protect(scores: np.ndarray, n_sink: int = 4, n_recent: int = 0) -> np.ndarray:
    """Make the first n_sink and last n_recent tokens always win the top-k."""
    s = np.array(scores, dtype=np.float64, copy=True)
    big = s.max() + 1.0
    if n_sink:
        s[..., :n_sink] = big
    if n_recent:
        s[..., -n_recent:] = big
    return s


def keep_mask(scores: np.ndarray, keep_ratio: float, n_sink: int = 4, n_recent: int = 0) -> np.ndarray:
    """Boolean mask of kept tokens: top keep_ratio fraction per row (e.g. per head)."""
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1]")
    s = protect(scores, n_sink, n_recent)
    n = s.shape[-1]
    k = max(1, int(round(keep_ratio * n)))
    idx = np.argpartition(-s, k - 1, axis=-1)[..., :k]
    mask = np.zeros_like(s, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    return mask


def retained_mass(mask: np.ndarray, attn: np.ndarray) -> float:
    """Share of a (future) request's attention that lands on kept tokens, averaged over rows.

    Used two ways: as a cheap proxy for answer quality, and as the drift signal
    (if it drops, the kept tokens no longer match what questions look at).
    """
    a = normalize(attn)
    return float(np.mean(np.sum(a * mask, axis=-1)))


def prior_budgets(prior_raw: np.ndarray, keep: float, n_sink: int = 4, mode: str = "global",
                  alpha_safeguard: float = 0.20) -> np.ndarray:
    """How many tokens each (layer, head) keeps under the base method's own allocation.

    mode="global": KVzip's allocation (kvpress KVzipPress.compress_post, layerwise=False): sinks get the top
      score, then the int(numel * (1 - keep)) lowest-scoring (layer, head, token) entries are dropped across the
      whole cache.
    mode="adakv": AdaKV's allocation (kvpress AdaKVPress): every layer keeps the same share; inside a layer the
      heads compete for it, after each head's top alpha_safeguard * n_kept tokens are protected.
    Returns an int array (layers, kv_heads).
    """
    if mode == "adakv":
        return _adakv_budgets(protect(prior_raw, n_sink), keep, alpha_safeguard)
    if mode != "global":
        raise ValueError(f"unknown prior allocation {mode!r}")
    s = protect(prior_raw, n_sink)
    flat = s.reshape(-1)
    n_drop = int(flat.size * (1.0 - keep))
    keep_flat = np.ones(flat.size, dtype=bool)
    if n_drop > 0:
        keep_flat[np.argpartition(flat, n_drop - 1)[:n_drop]] = False
    return keep_flat.reshape(s.shape).sum(axis=-1)


def _adakv_budgets(s: np.ndarray, keep: float, alpha: float) -> np.ndarray:
    n_layers, n_heads, n_tok = s.shape
    ratio = 1.0 - keep   # same arithmetic as kvpress compute_n_kept(k_len, compression_ratio)
    n_kept = 0 if ratio >= 1.0 else max(1, int(n_tok * (1 - ratio)))
    n_safe = (max(1, int(n_kept * alpha)) if n_kept > 0 else 0) if alpha > 0 else 0
    out = np.zeros((n_layers, n_heads), dtype=int)
    for li in range(n_layers):
        x = s[li].astype(np.float64).copy()
        if n_safe > 0:
            top = np.argpartition(-x, n_safe - 1, axis=-1)[:, :n_safe]
            np.put_along_axis(x, top, np.inf, axis=-1)
        flat = x.reshape(-1)
        n_drop = n_heads * (n_tok - n_kept)
        keep_flat = np.ones(flat.size, dtype=bool)
        if n_drop > 0:
            keep_flat[np.argpartition(flat, n_drop - 1)[:n_drop]] = False
        out[li] = keep_flat.reshape(n_heads, n_tok).sum(axis=-1)
    return out


def mask_with_budgets(scores: np.ndarray, budgets: np.ndarray, n_sink: int = 4) -> np.ndarray:
    """Boolean keep-mask (layers, kv_heads, ctx): in each head keep its budget of highest-scoring tokens."""
    s = protect(scores, n_sink)
    order = np.argsort(-s, axis=-1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(s.shape[-1])[None, None, :].repeat(s.shape[0], 0).repeat(s.shape[1], 1), axis=-1)
    return ranks < budgets[..., None]
