import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nq_diag  # noqa: E402


def test_diag_runs_on_fake_outputs(tmp_path, capsys):
    qs = [{"qid": str(i), "question": f"q{i}", "answers": ["a"], "region": i % 3,
           "evidence": [10 * (i % 4), 10 * (i % 4) + 5]} for i in range(30)]
    (tmp_path / "d.jsonl").write_text(json.dumps({"doc_id": "P", "questions": qs}) + "\n")
    run = tmp_path / "nq_shuffled"
    run.mkdir()
    fut = [str(i) for i in range(20, 30)]
    rows, diag = [], []
    for q in fut:
        rows += [{"doc": "nq-P", "qid": q, "method": "closed_book", "keep": 0.0, "n_history": 0, "correct": 0.0},
                 {"doc": "nq-P", "qid": q, "method": "full_cache", "keep": 1.0, "n_history": 0, "correct": 1.0},
                 {"doc": "nq-P", "qid": q, "method": "kvzip", "keep": 0.2, "n_history": 0, "correct": 0.0},
                 {"doc": "nq-P", "qid": q, "method": "hapc", "keep": 0.2, "n_history": 20, "correct": 1.0},
                 {"doc": "nq-P", "qid": q, "method": "evidence_oracle_alloc", "keep": 0.2, "n_history": 0, "correct": 1.0}]
        diag += [{"qid": q, "method": "hapc", "n_history": n, "keep": 0.2, "evidence_tokens": 5,
                  "retention": 0.3 + 0.01 * n, "retention_any_head": 0.9} for n in (0, 10, 20)]
    pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
    (run / "meta.jsonl").write_text(json.dumps({"doc": "nq-P", "history_qids": [str(i) for i in range(20)],
                                                "future_qids": fut, "diag": diag}) + "\n")
    nq_diag.main(["--runs", str(run), "--nq-docs", str(tmp_path / "d.jsonl"), "--history", "20"])
    out = capsys.readouterr().out
    assert "REPEATED" in out and "evidence-oracle" in out and "KVzip(=HAPC N=0)" in out
