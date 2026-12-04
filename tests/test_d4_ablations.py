"""Ablation pieces that need no model: profile budgets, logged shares, profile builder, summary options."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest  # noqa: F401

from hapc.alloc import (AllocConfig, alloc_budgets_from_history, alloc_budgets_from_profile,
                        history_budget_shares)
from hapc.scoring import prior_budgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import alloc_tune_summary as ats  # noqa: E402
import build_head_profile as bhp  # noqa: E402

L, H, T, S = 4, 2, 200, 4


def _setup():
    rng = np.random.default_rng(1)
    base = prior_budgets(rng.normal(size=(L, H, T)), 0.2, S)
    hist = [rng.random((L, H, T)) ** 6 for _ in range(20)]
    return base, hist


def test_alloc_only_uses_prior_tokens_and_needs_history():
    import pytest
    pytest.importorskip("kvpress")          # runner imports KVPress (present on HiPerGator)
    from hapc.runner import GENERIC_QUESTIONS, history_scores, needs_history
    prior = np.random.default_rng(0).random((L, H, T))
    assert history_scores("alloc_only", [prior * 0 + 1], prior) is prior
    assert needs_history("alloc_only") and len(GENERIC_QUESTIONS) == 10


def test_shares_sum_to_one_and_profile_reproduces_history_budgets():
    base, hist = _setup()
    cfg = AllocConfig(beta_max=0.25, n0_alloc=5, sinks=S)
    sh = history_budget_shares(base, hist, 0.95, cfg)
    assert sh.shape == (L, H) and abs(sh.sum() - 1) < 1e-9
    b_hist, beta_h = alloc_budgets_from_history(base, hist, 0.95, cfg)
    b_prof, beta_p = alloc_budgets_from_profile(base, sh, len(hist), cfg, T)
    assert beta_h == beta_p and b_prof.sum() == base.sum()
    assert np.abs(b_prof - b_hist).max() <= 1          # same shares -> same budgets up to rounding
    b0, beta0 = alloc_budgets_from_profile(base, sh, 0, cfg, T)
    assert beta0 == 0.0 and np.array_equal(b0, base)


def test_build_head_profile(tmp_path):
    run = tmp_path / "nq_shuffled"
    run.mkdir()
    a = np.full((L, H), 1.0 / (L * H))
    b = np.zeros((L, H)); b[0, 0] = 1.0
    metas = [{"doc": "d1", "hist_shares": {"0.2": a.tolist()}}, {"doc": "d2", "hist_shares": {"0.2": b.tolist()}}]
    (run / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in metas) + "\n")
    out = tmp_path / "prof.json"
    bhp.main(["--runs", str(run), "--out", str(out)])
    prof = json.loads(out.read_text())
    sh = np.asarray(prof["shares"]["0.2"])
    assert prof["n_documents"] == 2 and abs(sh.sum() - 1) < 1e-12 and sh[0, 0] > sh[1, 1]


def test_summary_method_and_unit(tmp_path, capsys):
    for order in ["squad_skewed", "squad_shuffled"]:
        run = tmp_path / "cfgs" / "ablate" / order
        run.mkdir(parents=True)
        rows = []
        for d in range(3):
            for q in range(2):
                base = {"doc": f"d{d}", "qid": str(q)}
                rows += [{**base, "method": "closed_book", "keep": 0.0, "n_history": 0, "correct": 0.0},
                         {**base, "method": "full_cache", "keep": 1.0, "n_history": 0, "correct": 1.0},
                         {**base, "method": "kvzip", "keep": 0.2, "n_history": 0, "correct": 0.0},
                         {**base, "method": "alloc_only", "keep": 0.2, "n_history": 20, "correct": 1.0}]
        pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
        (run / "meta.jsonl").write_text("")
    ats.main(["--configs", str(tmp_path / "cfgs" / "*"), "--checkpoints", "20", "--keeps", "0.2",
              "--method", "alloc_only"])
    out = capsys.readouterr().out
    assert "alloc_only, unit=doc" in out and "+100.0" in out
