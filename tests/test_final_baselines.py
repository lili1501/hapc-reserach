import numpy as np

from hapc.alloc import headkv_budgets
from hapc.data import Question


def test_headkv_budgets_keep_total_and_follow_scores():
    s = np.array([[0.0, 1.0], [3.0, 0.0]])
    for pool in (0.0, 0.5, 1.0):
        b = headkv_budgets(s, total=400, n_tokens=1000, pool=pool, sinks=4)
        assert b.sum() == 400 and b.shape == (2, 2) and b.min() >= 4
    b = headkv_budgets(s, total=400, n_tokens=1000, pool=0.5, sinks=4)
    assert b[1, 0] > b[0, 1] > b[0, 0]
    assert (headkv_budgets(s, 400, 1000, 0.0) == 100).all()


def test_ruler_grading_all_vs_any():
    import pytest
    runner = pytest.importorskip("hapc.runner")
    q_all = Question(qid="vt_1", text="t", answers=["X1", "Y2"], prefix="A:", match_all=True)
    assert runner.grade(q_all, "X1 Y2")["correct"] == 1.0 and runner.grade(q_all, "X1")["correct"] == 0.0
    q_any = Question(qid="qa_1", text="t", answers=["Paris", "paris france"], prefix="A:")
    assert runner.grade(q_any, "It is Paris")["correct"] == 1.0
    assert runner.format_question(q_any) == "t"


def test_adakv_budgets_equal_share_per_layer_and_safeguard():
    from hapc.scoring import prior_budgets
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((3, 4, 300)) * np.array([1, 5, 0.2, 2])[None, :, None]
    b = prior_budgets(raw, 0.2, n_sink=4, mode="adakv")
    n_kept = max(1, int(300 * (1 - (1 - 0.2))))     # kvpress compute_n_kept arithmetic (59 here)
    assert (b.sum(axis=1) == 4 * n_kept).all()      # every layer keeps the same share
    assert b.min() >= int(n_kept * 0.2)              # safeguard: each head keeps >= 20% of n_kept
