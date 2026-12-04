"""HAPC-Alloc: let query history move the per-head KV budgets.

Today (allocation=prior) KVzip decides how many tokens each (layer, KV head)
keeps, and history only decides *which* tokens are kept inside each head.
Our own ablation showed the per-head split is worth ~40 points and token
choice ~2, so here history is allowed to move the split as well:

    budget[l, h] = (1 - beta_n) * prior_budget[l, h] + beta_n * history_budget[l, h]
    beta_n       = beta_max * n / (n + n0_alloc)          (0 before any question)

The blended budgets are rounded so the total number of kept entries is
exactly the same as the prior's (same memory), every head keeps at least its
sink tokens, and no head keeps more tokens than it has.

Two ways to turn history scores into per-head budgets:

* ``mode="mass"`` (default, AdaKV-style): rank the per-head-normalised history
  scores of all (layer, head, token) entries together and keep the global top
  ``total - sinks`` entries. This keeps as much past-question attention mass
  as possible across heads, so focused heads get more slots.
* ``mode="coverage"``: give each head budget in proportion to the number of
  tokens it needs to cover ``coverage`` (e.g. 90%) of its history attention,
  so heads whose attention is spread out get more slots.

All functions work on CPU or GPU tensors. Shapes:
    L = layers, H = KV heads, T = context tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class AllocConfig:
    beta_max: float = 0.5      # how far history may move the budgets (0 = KVzip budgets)
    n0_alloc: float = 5.0      # history weight grows as n / (n + n0_alloc)
    mode: str = "mass"         # "mass" or "coverage"
    coverage: float = 0.9      # only used for mode="coverage"
    sinks: int = 4             # first tokens always kept (attention sinks)
    floor: float = 0.0         # every head keeps >= floor * its KVzip budget (0 = no floor)


def beta_schedule(n_past: int, beta_max: float, n0_alloc: float) -> float:
    """History weight on the budgets after ``n_past`` questions."""
    if n_past <= 0 or beta_max <= 0:
        return 0.0
    return float(beta_max) * n_past / (n_past + n0_alloc)


def _as_tensor_lht(scores) -> torch.Tensor:
    """Accept a [L, H, T] tensor or a list of per-layer [H, T] tensors."""
    if isinstance(scores, (list, tuple)):
        scores = torch.stack([s.reshape(s.shape[-2], s.shape[-1]) for s in scores])
    if scores.dim() == 4 and scores.shape[0] == 1:   # [1, L, H, T]
        scores = scores[0]
    if scores.dim() != 3:
        raise ValueError(f"expected [L, H, T] scores, got shape {tuple(scores.shape)}")
    return scores.float()


def round_with_bounds(x: torch.Tensor, total: int, lo, hi) -> torch.Tensor:
    """Integer vector proportional to ``x`` that sums exactly to ``total``.

    Finds a scale ``lam`` with sum(clamp(lam * x, lo, hi)) == total (bisection,
    the sum is monotone in lam), floors, then hands out the remainder to the
    entries with the largest fractional parts that are still below ``hi``.
    """
    x = x.float().clamp_min(0) + 1e-12
    lo = torch.as_tensor(lo, dtype=torch.float32, device=x.device).expand_as(x)
    hi = torch.as_tensor(hi, dtype=torch.float32, device=x.device).expand_as(x)
    if total < lo.sum().item() - 1e-6 or total > hi.sum().item() + 1e-6:
        raise ValueError(f"total={total} outside [{lo.sum().item()}, {hi.sum().item()}]")

    def mass(lam: float) -> float:
        return torch.clamp(lam * x, lo, hi).sum().item()

    a, b = 0.0, 1.0
    while mass(b) < total:
        b *= 2.0
        if b > 1e30:
            break
    for _ in range(100):
        m = 0.5 * (a + b)
        if mass(m) < total:
            a = m
        else:
            b = m
    y = torch.clamp(b * x, lo, hi)
    out = torch.floor(y)
    out = torch.maximum(out, torch.ceil(lo - 1e-6))     # lo is an integer bound
    rem = int(round(total - out.sum().item()))
    flat_out, flat_hi, frac = out.view(-1), hi.reshape(-1), (y - torch.floor(y)).reshape(-1)
    if rem > 0:
        room = flat_out < flat_hi - 0.5
        order = torch.argsort(torch.where(room, frac, torch.full_like(frac, -1.0)), descending=True)
        i = 0
        while rem > 0:
            j = order[i % order.numel()]
            if flat_out[j] < flat_hi[j] - 0.5:
                flat_out[j] += 1
                rem -= 1
            i += 1
            if i > 10 * order.numel():
                raise RuntimeError("could not place remainder")
    elif rem < 0:
        lo_flat = lo.reshape(-1)
        order = torch.argsort(frac)
        i = 0
        while rem < 0:
            j = order[i % order.numel()]
            if flat_out[j] > lo_flat[j] + 0.5:
                flat_out[j] -= 1
                rem += 1
            i += 1
            if i > 10 * order.numel():
                raise RuntimeError("could not remove excess")
    return out.long()


def _normalised_history(hist: torch.Tensor, sinks: int) -> torch.Tensor:
    """Per-head distribution over non-sink tokens (uniform if a head is all zero)."""
    h = hist[..., sinks:].clamp_min(0).float()
    s = h.sum(-1, keepdim=True)
    uniform = torch.full_like(h, 1.0 / max(h.shape[-1], 1))
    return torch.where(s > 0, h / s.clamp_min(1e-30), uniform)


def history_budgets(hist, total: int, sinks: int = 4, mode: str = "mass",
                    coverage: float = 0.9) -> torch.Tensor:
    """Per-(layer, head) budgets implied by history alone; sums exactly to ``total``.

    ``hist``: decayed history scores, [L, H, T] (or list of [H, T]).
    ``total``: total kept entries over all heads, sinks included (same as the prior's).
    """
    hist = _as_tensor_lht(hist)
    L, H, T = hist.shape
    free_total = total - L * H * sinks
    if free_total < 0:
        raise ValueError("budget smaller than the sink tokens")
    p = _normalised_history(hist, sinks)                          # [L, H, T - sinks]

    if mode == "mass":
        flat = p.reshape(-1)
        k = min(free_total, flat.numel())
        idx = torch.topk(flat, k, sorted=False).indices
        counts = torch.zeros(flat.numel(), device=flat.device)
        counts[idx] = 1
        free = counts.view(L, H, T - sinks).sum(-1)
    elif mode == "coverage":
        srt = torch.sort(p, dim=-1, descending=True).values
        need = (torch.cumsum(srt, -1) < coverage).sum(-1).float() + 1.0
        free = round_with_bounds(need, free_total, 0, T - sinks).float()
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return free.long() + sinks


def blend_budgets(prior_budgets: torch.Tensor, hist_budgets: torch.Tensor,
                  beta: float, sinks: int, n_tokens: int, floor: float = 0.0) -> torch.Tensor:
    """(1 - beta) * prior + beta * history, rounded to the prior's exact total.

    ``floor``: each head keeps at least floor * its prior (KVzip) budget, so a strong
    history weight cannot starve a head; the slots it needs come from the other heads.
    """
    prior_budgets = prior_budgets.long()
    total = int(prior_budgets.sum().item())
    if beta <= 0:
        return prior_budgets.clone()
    if int(hist_budgets.sum().item()) != total:
        raise ValueError("history budgets must have the same total as the prior budgets")
    mix = (1.0 - beta) * prior_budgets.float() + beta * hist_budgets.float()
    lo = torch.full_like(mix, float(min(sinks, n_tokens)))
    if floor > 0:
        lo = torch.maximum(lo, torch.floor(min(floor, 1.0) * prior_budgets.float()))
    return round_with_bounds(mix, total, lo, n_tokens)


def hapc_alloc_budgets(prior_budgets: torch.Tensor, hist, n_past: int,
                       cfg: AllocConfig) -> torch.Tensor:
    """One call for the runner: KVzip budgets + history scores -> HAPC-Alloc budgets."""
    hist = _as_tensor_lht(hist)
    beta = beta_schedule(n_past, cfg.beta_max, cfg.n0_alloc)
    if beta <= 0:
        return prior_budgets.long().clone()
    total = int(prior_budgets.sum().item())
    hb = history_budgets(hist.to(prior_budgets.device), total, cfg.sinks, cfg.mode, cfg.coverage)
    return blend_budgets(prior_budgets, hb, beta, cfg.sinks, hist.shape[-1], cfg.floor)


def budget_stats(budgets, prior_budgets, sinks: int) -> dict:
    """How unevenly HAPC-Alloc spread the budget, relative to KVzip's (numpy or torch in)."""
    import numpy as np
    b = np.asarray(budgets, dtype=np.float64)
    p = np.asarray(prior_budgets, dtype=np.float64)
    ratio = b / np.maximum(p, 1)
    srt = np.sort(b.ravel())
    n = srt.size
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum())) if srt.sum() > 0 else 0.0
    return {
        "starved_share": float((b <= sinks + 1).mean()),           # heads left with (almost) only the sinks
        "below_quarter_share": float((ratio < 0.25).mean()),        # heads with < 25% of their KVzip budget
        "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max()),
        "gini": gini, "gini_prior": float(_gini(p)),
    }


def _gini(x):
    import numpy as np
    srt = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n = srt.size
    return (2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum()) if srt.sum() > 0 else 0.0


def topk_mask_with_budgets(scores, budgets: torch.Tensor, sinks: int = 4) -> torch.Tensor:
    """Reference selection: in each head keep the top-``budget`` tokens by ``scores``.

    Sinks are always kept. Returns a bool mask [L, H, T] (True = keep).
    Use your existing ``mask_with_budgets`` if it already does this; this
    version is here so the new allocation can be tested on its own.
    """
    s = _as_tensor_lht(scores).clone()
    s[..., :sinks] = float("inf")
    order = torch.argsort(s, dim=-1, descending=True)
    ranks = torch.empty_like(order)
    ar = torch.arange(s.shape[-1], device=s.device).expand_as(order)
    ranks.scatter_(-1, order, ar)
    return ranks < budgets.to(s.device).unsqueeze(-1)


def alloc_budgets_from_history(prior_budgets_np, history_attn: list, lam: float, cfg: AllocConfig):
    """Runner helper (numpy in, numpy out): KVzip budgets + raw past-question attentions -> HAPC-Alloc budgets.

    ``history_attn``: list of (layers, kv_heads, ctx) attention shares of the past questions (oldest first).
    The history signal is the same bias-corrected decayed average HAPC uses (HistoryScorer, mode "decay").
    Returns (budgets int array (layers, kv_heads), beta_n).
    """
    import numpy as np

    from .scoring import HistoryScorer

    prior_budgets_np = np.asarray(prior_budgets_np).astype(np.int64)
    n = len(history_attn)
    beta = beta_schedule(n, cfg.beta_max, cfg.n0_alloc)
    if beta <= 0:
        return prior_budgets_np.copy(), 0.0
    sc = HistoryScorer("decay", lam=lam)
    for a in history_attn:
        sc.update(a)
    hist = torch.from_numpy(np.asarray(sc.history_score(), dtype=np.float32))
    b = hapc_alloc_budgets(torch.from_numpy(prior_budgets_np), hist, n, cfg)
    return b.numpy().astype(np.int64), beta


def history_budget_shares(prior_budgets_np, history_attn: list, lam: float, cfg: AllocConfig):
    """Per-head share of the budget that history ALONE would give (layers, kv_heads), sums to 1.

    Logged on tuning documents and averaged into a document-independent head profile
    (scripts/build_head_profile.py), the HeadKV-style baseline.
    """
    import numpy as np

    from .scoring import HistoryScorer

    prior_budgets_np = np.asarray(prior_budgets_np).astype(np.int64)
    sc = HistoryScorer("decay", lam=lam)
    for a in history_attn:
        sc.update(a)
    hist = torch.from_numpy(np.asarray(sc.history_score(), dtype=np.float32))
    total = int(prior_budgets_np.sum())
    hb = history_budgets(hist, total, cfg.sinks, cfg.mode, cfg.coverage).numpy().astype(np.float64)
    return hb / total


def alloc_budgets_from_profile(prior_budgets_np, shares, n_past: int, cfg: AllocConfig, n_tokens: int):
    """Like alloc_budgets_from_history, but the history budgets come from a FIXED head profile
    (per-head shares learned once on other documents) instead of this document's past questions.
    Same blend weight beta_n, same total memory. Returns (budgets, beta_n)."""
    import numpy as np

    prior_budgets_np = np.asarray(prior_budgets_np).astype(np.int64)
    beta = beta_schedule(n_past, cfg.beta_max, cfg.n0_alloc)
    if beta <= 0:
        return prior_budgets_np.copy(), 0.0
    total = int(prior_budgets_np.sum())
    sh = torch.as_tensor(np.asarray(shares, dtype=np.float32))
    hb = round_with_bounds(sh * total, total, cfg.sinks, n_tokens)
    b = blend_budgets(torch.from_numpy(prior_budgets_np), hb, beta, cfg.sinks, n_tokens, cfg.floor)
    return b.numpy().astype(np.int64), beta


def headkv_budgets(head_scores: np.ndarray, total: int, n_tokens: int, pool: float, sinks: int = 4) -> np.ndarray:
    """HeadKV allocation: (1 - pool) of the budget split equally, `pool` of it in proportion to head scores."""
    s = np.clip(np.asarray(head_scores, dtype=np.float64), 0, None)
    share = s / s.sum() if s.sum() > 0 else np.full_like(s, 1.0 / s.size)
    x = (1.0 - pool) * total / s.size + pool * total * share
    lo = min(sinks, n_tokens)
    return round_with_bounds(torch.from_numpy(x), int(total), lo, n_tokens).numpy().astype(int)
