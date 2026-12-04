import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import week1_summary as ws  # noqa: E402


def test_week1_summary(tmp_path, capsys):
    run = tmp_path / "week1_main_nq" / "nq_shuffled"
    run.mkdir(parents=True)
    rows = []
    for d in range(3):
        for q in range(4):
            b = {"doc": f"d{d}", "qid": str(q)}
            rows += [{**b, "method": "closed_book", "keep": 0.0, "n_history": 0, "correct": 0.0},
                     {**b, "method": "full_cache", "keep": 1.0, "n_history": 0, "correct": 1.0},
                     {**b, "method": "kvzip", "keep": 0.2, "n_history": 0, "correct": 0.5},
                     {**b, "method": "keydiff", "keep": 0.2, "n_history": 0, "correct": 0.0},
                     {**b, "method": "hapc", "keep": 0.2, "n_history": 10, "correct": 1.0}]
    pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
    metas = [{"doc": f"d{d}", "skipped_methods": {"kvzap": "OSError"}, "probe_questions": ["A?", "B?"],
              "probe_parsed": 4, "actual_compression": {"duo_attention": {"0.2": 0.7}}} for d in range(3)]
    (run / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in metas) + "\n")
    ws.main(["--runs", str(tmp_path / "week1_main_nq" / "*"), "--keeps", "0.2"])
    out = capsys.readouterr().out
    assert "kvzap" in out and "keydiff" in out and "+50.0" in out and "-50.0" in out and "4.0 parsed" in out and "removed 70%" in out
