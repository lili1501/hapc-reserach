import json

from hapc.repeat_streams import controlled_repeat_order, evidence_key, load_nq_documents


def _questions(n_sent=40, per_sent=3):
    qs = []
    for k in range(n_sent):
        for j in range(per_sent):
            qs.append({"question": f"q{j} about sentence {k}", "answers": [f"a{k}"],
                       "region": k // 4, "evidence": [100 * k, 100 * k + 50]})
    return qs


def test_rates_are_hit_exactly():
    qs = _questions()
    for rate in [0.0, 0.1, 0.25, 0.5, 1.0]:
        order, achieved = controlled_repeat_order(qs, 20, 20, rate, seed=1)
        assert order is not None and len(order) == 40
        assert abs(achieved - rate) < 1e-9
        hist, fut = order[:20], order[20:]
        assert {q["question"] for q in hist}.isdisjoint({q["question"] for q in fut})  # no duplicates
        assert len({evidence_key(q) for q in hist}) == 20


def test_infeasible_rate_reported():
    qs = _questions(n_sent=25, per_sent=1)          # no paraphrases at all
    order, why = controlled_repeat_order(qs, 20, 5, 0.4)
    assert order is None and "paraphrase" in why


def test_load_nq_split(tmp_path):
    p = tmp_path / "d.jsonl"
    with open(p, "w") as f:
        for i in range(25):
            f.write(json.dumps({"doc_id": f"d{i:02d}", "questions": [{}] * 50}) + "\n")
    tune = load_nq_documents(str(p), "tune")
    ev = load_nq_documents(str(p), "eval", max_docs=5)
    assert len(tune) == 10 and len(ev) == 5
    assert {d["doc_id"] for d in tune}.isdisjoint({d["doc_id"] for d in ev})
