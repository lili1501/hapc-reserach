import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nq_cd_repeat  # noqa: E402


def test_cd_repeat_from_fake_run(tmp_path):
    qs = [{"qid": str(i), "question": f"q{i} about {i % 3}", "answers": [f"a{i % 3}"], "region": i % 3,
           "evidence": [10 * (i % 3), 10 * (i % 3) + 5]} for i in range(30)]
    (tmp_path / "docs.jsonl").write_text(json.dumps({"doc_id": "P", "questions": qs}) + "\n")
    run = tmp_path / "nq_shuffled"
    run.mkdir()
    fut = [str(i) for i in range(20, 30)]
    rows = []
    for q in fut:   # questions 20-24: closed-book right (memorized); 25-29: context-dependent
        rows.append({"doc": "nq-P", "qid": q, "method": "closed_book", "correct": float(int(q) < 25)})
        rows.append({"doc": "nq-P", "qid": q, "method": "full_cache", "correct": 1.0})
    pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
    (run / "meta.jsonl").write_text(json.dumps({"doc": "nq-P", "history_qids": [str(i) for i in range(20)],
                                                "future_qids": fut}) + "\n")
    out = tmp_path / "s.json"
    nq_cd_repeat.main(["--runs", str(run), "--nq-docs", str(tmp_path / "docs.jsonl"), "--history", "10",
                       "--out", str(out)])
    s = json.loads(out.read_text())
    assert abs(s["filter"]["context_dependent"] - 0.5) < 1e-9
    by = {r["subset"]: r for r in s["repeat"]}
    assert by["all"]["questions"] == 10 and by["context_dependent"]["questions"] == 5
    assert by["all"]["evidence"] == 1.0 and by["context_dependent"]["evidence"] == 1.0
