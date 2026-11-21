import numpy as np
import pytest

from hapc.scoring import HistoryScorer, keep_mask, normalize, retained_mass


def onehot(i, n=10):
    a = np.full(n, 1e-6)
    a[i] = 1.0
    return a


def test_decay_bias_correction_keeps_scale():
    sc = HistoryScorer("decay", lam=0.9)
    sc.update(onehot(3))
    s = sc.history_score()
    assert np.isclose(s.sum(), 1.0)  # without correction it would sum to 0.1
    assert s.argmax() == 3


def test_decay_prefers_recent_requests():
    sc = HistoryScorer("decay", lam=0.5)
    for _ in range(3):
        sc.update(onehot(1))
    sc.update(onehot(7))
    s = sc.history_score()
    assert s[7] > s[1] > 0.4  # with lam=0.5 the newest request outweighs three older ones


def test_window_is_mean_of_last_n():
    sc = HistoryScorer("window", window=2)
    for i in (0, 1, 2):
        sc.update(onehot(i))
    s = sc.history_score()
    assert s[0] < 1e-3 and np.isclose(s[1], s[2])


def test_mean_mode_weights_all_equally():
    sc = HistoryScorer("mean")
    for i in (0, 1, 2, 3):
        sc.update(onehot(i))
    s = sc.history_score()
    assert np.allclose(s[:4], 0.25, atol=1e-4)


def test_prior_blend_shifts_from_prior_to_history():
    prior = onehot(9)
    sc = HistoryScorer("decay", lam=0.9, prior=prior, n0=10)
    assert sc.alpha() == 1.0 and sc.score().argmax() == 9  # cold start = prior only
    for _ in range(10):
        sc.update(onehot(2))
    assert np.isclose(sc.alpha(), 0.5)
    for _ in range(80):  # 90 requests in total
        sc.update(onehot(2))
    assert np.isclose(sc.alpha(), 0.1) and sc.score().argmax() == 2


def test_works_on_layer_head_token_arrays():
    rng = np.random.default_rng(0)
    sc = HistoryScorer("decay", prior=rng.random((3, 2, 50)))
    sc.update(rng.random((3, 2, 50)))
    s = sc.score()
    assert s.shape == (3, 2, 50) and np.allclose(s.sum(-1), 1.0)


def test_keep_mask_ratio_and_sinks():
    s = np.arange(100, dtype=float)  # last tokens score highest
    m = keep_mask(s, 0.1, n_sink=4)
    assert m.sum() == 10 and m[:4].all()


def test_retained_mass():
    attn = normalize(np.array([0.0, 0.5, 0.5, 0.0]))
    assert retained_mass(np.array([0, 1, 0, 0], bool), attn) == pytest.approx(0.5)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        HistoryScorer("decay", lam=1.0)
    with pytest.raises(RuntimeError):
        HistoryScorer("decay").score()


def test_rank_blend_and_prior_transforms_keep_order():
    from hapc.scoring import rank01, transform_prior
    raw = np.array([[-3.0, 0.5, 2.0, 10.0]])
    for how in ("shift", "rank", "softmax"):
        p = transform_prior(raw, how)
        assert np.allclose(p.sum(-1), 1) and list(np.argsort(p[0])) == [0, 1, 2, 3]
    assert np.allclose(rank01(raw), [[0, 1 / 3, 2 / 3, 1]])
    sc = HistoryScorer("decay", prior=transform_prior(raw, "shift"), n0=1e9, blend="rank")
    sc.update(np.array([[1.0, 0, 0, 0]]))
    assert sc.score().argmax() == 3  # huge n0: prior still dominates under rank blending


def test_prior_budgets_and_mask():
    import numpy as np
    from hapc.scoring import mask_with_budgets, prior_budgets
    rng = np.random.default_rng(0)
    prior = rng.random((2, 3, 50))
    prior[0, 0] += 5.0                       # one head is far more important globally
    b = prior_budgets(prior, keep=0.2, n_sink=2)
    assert b.sum() == prior.size - int(prior.size * 0.8)
    assert b[0, 0] == b.max() and b[0, 0] > b[1, 2]   # uneven budgets follow the prior
    m = mask_with_budgets(prior, b, n_sink=2)
    assert (m.sum(-1) == b).all() and m[..., :2].all()  # budgets respected, sinks kept
