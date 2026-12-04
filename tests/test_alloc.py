import torch

from hapc.alloc import (AllocConfig, beta_schedule, blend_budgets, hapc_alloc_budgets,
                        history_budgets, round_with_bounds, topk_mask_with_budgets)

L, H, T, S = 3, 4, 50, 4


def _prior_budgets(total):
    g = torch.Generator().manual_seed(0)
    w = torch.rand(L, H, generator=g) + 0.1
    return round_with_bounds(w, total, S, T)


def test_round_with_bounds_exact_and_bounded():
    for total in [L * H * S, 200, 377, L * H * T]:
        x = torch.rand(L, H)
        b = round_with_bounds(x, total, S, T)
        assert int(b.sum()) == total
        assert int(b.min()) >= S and int(b.max()) <= T


def test_beta_schedule():
    assert beta_schedule(0, 0.5, 5) == 0.0
    assert abs(beta_schedule(5, 0.5, 5) - 0.25) < 1e-9
    assert beta_schedule(1000, 0.5, 5) < 0.5


def test_history_budgets_total_and_bounds():
    hist = torch.rand(L, H, T)
    for mode in ["mass", "coverage"]:
        hb = history_budgets(hist, 300, S, mode)
        assert int(hb.sum()) == 300
        assert int(hb.min()) >= S and int(hb.max()) <= T


def test_mass_mode_favours_focused_heads():
    hist = torch.full((1, 2, T), 1.0)          # head 1 spread out
    hist[0, 0, S:S + 3] = 1000.0               # head 0 focused on 3 tokens
    hb = history_budgets(hist, 2 * S + 6, S, "mass")
    assert int(hb[0, 0]) - S == 3              # the 3 hot tokens of head 0 win


def test_coverage_mode_favours_spread_heads():
    hist = torch.full((1, 2, T), 1.0)
    hist[0, 0, S:S + 3] = 1000.0
    hb = history_budgets(hist, 2 * S + 20, S, "coverage")
    assert int(hb[0, 1]) > int(hb[0, 0])


def test_beta_zero_returns_prior():
    prior = _prior_budgets(300)
    out = hapc_alloc_budgets(prior, torch.rand(L, H, T), n_past=0, cfg=AllocConfig())
    assert torch.equal(out, prior)
    out = blend_budgets(prior, prior, 0.0, S, T)
    assert torch.equal(out, prior)


def test_blend_keeps_total_and_moves_toward_history():
    prior = _prior_budgets(300)
    hist = torch.rand(L, H, T)
    hb = history_budgets(hist, 300, S)
    full = blend_budgets(prior, hb, 1.0, S, T)
    assert torch.equal(full, hb)
    half = hapc_alloc_budgets(prior, hist, n_past=20, cfg=AllocConfig(beta_max=0.5, n0_alloc=5))
    assert int(half.sum()) == 300
    d_prior = (half - prior).abs().sum()
    d_hist = (half - hb).abs().sum()
    assert d_prior <= (hb - prior).abs().sum() and d_hist <= (hb - prior).abs().sum()


def test_topk_mask_respects_budgets_and_sinks():
    prior = _prior_budgets(300)
    mask = topk_mask_with_budgets(torch.rand(L, H, T), prior, S)
    assert torch.equal(mask.sum(-1), prior)
    assert bool(mask[..., :S].all())


def test_list_input():
    hist = [torch.rand(1, H, T) for _ in range(L)]
    hb = history_budgets(hist, 300, S)
    assert hb.shape == (L, H)


def test_floor_protects_every_head_and_keeps_total():
    from hapc.alloc import budget_stats
    prior = _prior_budgets(300)
    hist = torch.zeros(L, H, T)
    hist[0, 0, S:S + 40] = 1.0                       # history wants everything in one head
    hb = history_budgets(hist, 300, S, "mass")
    no_floor = blend_budgets(prior, hb, 1.0, S, T, floor=0.0)
    with_floor = blend_budgets(prior, hb, 1.0, S, T, floor=0.5)
    assert int(with_floor.sum()) == 300 == int(no_floor.sum())
    assert bool((with_floor >= torch.floor(0.5 * prior.float()).long()).all())
    assert budget_stats(no_floor, prior, S)["min_ratio"] < 0.5 <= budget_stats(with_floor, prior, S)["min_ratio"]
    full = blend_budgets(prior, hb, 1.0, S, T, floor=1.0)
    assert torch.equal(full, prior)                   # floor 1 = KVzip budgets


def test_budget_stats_fields():
    from hapc.alloc import budget_stats
    prior = _prior_budgets(300)
    st = budget_stats(prior, prior, S)
    assert st["min_ratio"] == 1.0 and abs(st["gini"] - st["gini_prior"]) < 1e-12
