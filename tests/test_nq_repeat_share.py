import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import nq_repeat_share as rs  # noqa: E402


def _doc(doc_id, evid_ids, dup_every=0):
    qs = []
    for i, k in enumerate(evid_ids):
        text = f"question about fact {k}" if dup_every and i % dup_every == 0 else f"q {i} on fact {k}"
        qs.append({"qid": f"{doc_id}-{i}", "question": text, "answers": [f"ans{k}"],
                   "region": k // 3, "evidence": [10 * k, 10 * k + 9]})
    return {"doc_id": doc_id, "questions": qs}


def test_flags():
    d = _doc("a", [0, 1, 2, 0, 5])
    f = rs.repeat_flags(d["questions"][:3], d["questions"][3:])
    assert f[0]["evidence"] and f[0]["paraphrase"] and not f[0]["duplicate"]
    assert not f[1]["evidence"] and not f[1]["paragraph"]          # fact 5 -> region 1, unseen


def test_all_same_fact_is_full_repeat():
    d = _doc("a", [7] * 30)
    r = rs.doc_shares(d, 10, 20, "shuffled", 3)
    assert r["evidence"] == 1.0 and r["paragraph"] == 1.0


def test_all_distinct_is_zero():
    d = _doc("a", list(range(30)))
    r = rs.doc_shares(d, 10, 20, "shuffled", 3)
    assert r["evidence"] == 0.0 and r["answer"] == 0.0


def test_too_few_questions_skipped():
    assert rs.doc_shares(_doc("a", list(range(10))), 10, 20, "shuffled", 1) is None


def test_main_runs(tmp_path):
    p = tmp_path / "docs.jsonl"
    with open(p, "w") as f:
        for i in range(15):
            f.write(json.dumps(_doc(f"d{i}", [j % (5 + i) for j in range(60)], dup_every=4)) + "\n")
    rs.main(["--docs", str(p), "--history", "20", "--future", "20", "--seeds", "2",
             "--out", str(tmp_path / "out")])
    rows = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert {r["split"] for r in rows} == {"tune", "eval", "all"}
    assert all(0 <= r["evidence"] <= 1 for r in rows)
