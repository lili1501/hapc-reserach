"""Wiring tests that need no model or KVPress: NQ documents, controlled streams, HAPC-Alloc helper."""
import json

import numpy as np

from hapc.alloc import AllocConfig, alloc_budgets_from_history
from hapc.data import Document, Question
from hapc.repeat_streams import evidence_key
from hapc.scoring import prior_budgets
from hapc.workloads import load_documents, stream_for


def _nq_file(tmp_path, n_docs=15, n_q=40):
    p = tmp_path / "nq_docs.jsonl"
    with open(p, "w") as f:
        for d in range(n_docs):
            text = " ".join(f"Sentence {k} says fact {k} ." for k in range(30))
            qs = [{"qid": f"{d}-{i}", "question": f"Question {i} about fact {i % 20}?", "answers": [f"fact {i % 20}"],
                   "region": (i % 20) // 5, "evidence": [30 * (i % 20), 30 * (i % 20) + 20]} for i in range(n_q)]
            f.write(json.dumps({"doc_id": f"Page {d:02d}", "title": f"Page {d:02d}", "text": text,
                                "paragraphs": [[0, len(text)]], "questions": qs}) + "\n")
    return p


def test_load_nq_documents_as_hapc_objects(tmp_path):
    p = _nq_file(tmp_path)
    tune = load_documents("nq", split="tune", n_docs=10, min_questions=30, nq_docs=p)
    ev = load_documents("nq", split="eval", n_docs=50, min_questions=30, nq_docs=p)
    assert len(tune) == 10 and len(ev) == 5
    assert {d.doc_id for d in tune}.isdisjoint({d.doc_id for d in ev})
    d = ev[0]
    assert isinstance(d, Document) and d.source == "nq" and isinstance(d.questions[0], Question)
    assert d.questions[0].evidence and isinstance(d.questions[0].evidence[0], tuple)
    starts = [q.evidence[0][0] for q in d.questions]
    assert starts == sorted(starts)                       # "ordered" = position in the page


def test_streams_for_nq(tmp_path):
    d = load_documents("nq", split="eval", n_docs=1, min_questions=30, nq_docs=_nq_file(tmp_path))[0]
    for mode in ["shuffled", "ordered", "skewed"]:     # skewed falls back to shuffled for NQ
        s = stream_for(d, mode, 30, seed=3)
        assert len(s) == 30 and len({q.qid for q in s}) == 30
    assert [q.qid for q in stream_for(d, "skewed", 30, seed=3)] == [q.qid for q in stream_for(d, "shuffled", 30, seed=3)]


def test_controlled_stream_with_question_objects(tmp_path):
    d = load_documents("nq", split="eval", n_docs=1, min_questions=30, nq_docs=_nq_file(tmp_path))[0]
    for rate in [0.0, 0.5, 1.0]:
        s = stream_for(d, "controlled", 18, seed=1, repeat_rate=rate, n_future=8)
        assert s is not None and len(s) == 18
        hist = {evidence_key(q) for q in s[:10]}
        got = sum(evidence_key(q) in hist for q in s[10:]) / 8
        assert abs(got - rate) < 1e-9


def test_controlled_stream_infeasible_returns_none(tmp_path):
    d = load_documents("nq", split="eval", n_docs=1, min_questions=30, nq_docs=_nq_file(tmp_path))[0]
    assert stream_for(d, "controlled", 40, seed=1, repeat_rate=1.0, n_future=10) is None  # 30 history > 20 sentences


def test_alloc_helper_matches_runner_contract():
    rng = np.random.default_rng(0)
    L, H, T, sinks = 4, 2, 200, 4
    prior_raw = rng.normal(size=(L, H, T))
    base = prior_budgets(prior_raw, 0.2, sinks)
    hist = [rng.random((L, H, T)) ** 6 for _ in range(10)]
    cfg = AllocConfig(beta_max=0.5, n0_alloc=5, mode="mass", sinks=sinks)
    b0, beta0 = alloc_budgets_from_history(base, [], 0.95, cfg)
    assert beta0 == 0.0 and np.array_equal(b0, base)              # no history -> KVzip budgets exactly
    b, beta = alloc_budgets_from_history(base, hist, 0.95, cfg)
    assert 0 < beta < 0.5 and b.shape == base.shape and b.dtype == np.int64
    assert b.sum() == base.sum() and b.min() >= sinks and b.max() <= T
    off, _ = alloc_budgets_from_history(base, hist, 0.95, AllocConfig(beta_max=0.0, sinks=sinks))
    assert np.array_equal(off, base)                              # --alloc-beta 0 reproduces allocation=prior
