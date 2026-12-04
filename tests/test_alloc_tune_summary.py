import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import alloc_tune_summary as ats  # noqa: E402


def test_summary_runs(tmp_path, capsys):
    run = tmp_path / "cfgs" / "mass_b0.25" / "squad_shuffled"
    run.mkdir(parents=True)
    rows = []
    for d in range(3):
        for q in range(4):
            base = {"doc": f"d{d}", "qid": str(q)}
            rows += [{**base, "method": "closed_book", "keep": 0.0, "n_history": 0, "correct": 0.0},
                     {**base, "method": "full_cache", "keep": 1.0, "n_history": 0, "correct": 1.0},
                     {**base, "method": "kvzip", "keep": 0.2, "n_history": 0, "correct": 0.0},
                     {**base, "method": "hapc", "keep": 0.2, "n_history": 20, "correct": 1.0}]
    pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
    meta = [{"doc": f"d{d}", "alloc": {"log": [{"keep": 0.2, "n_history": 20, "starved_share": 0.1,
                                                 "min_ratio": 0.3, "moved_share": 0.4}]}} for d in range(3)]
    (run / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
    ats.main(["--configs", str(tmp_path / "cfgs" / "*"), "--checkpoints", "20", "--keeps", "0.2"])
    out = capsys.readouterr().out
    assert "mass_b0.25" in out and "+100.0" in out and "starved 10.0%" in out


def test_summary_old_runs_without_stats(tmp_path, capsys):
    run = tmp_path / "cfgs" / "mass_b1.0" / "squad_skewed"
    run.mkdir(parents=True)
    rows = []
    for q in range(3):
        base = {"doc": "d0", "qid": str(q)}
        rows += [{**base, "method": "closed_book", "keep": 0.0, "n_history": 0, "correct": 0.0},
                 {**base, "method": "full_cache", "keep": 1.0, "n_history": 0, "correct": 1.0},
                 {**base, "method": "kvzip", "keep": 0.2, "n_history": 0, "correct": 1.0},
                 {**base, "method": "hapc", "keep": 0.2, "n_history": 20, "correct": 0.0}]
    pd.DataFrame(rows).to_csv(run / "rows.csv", index=False)
    (run / "meta.jsonl").write_text(json.dumps({"doc": "d0", "alloc": {"log": [
        {"keep": 0.2, "n_history": 20, "moved_share": 0.5, "same_total": True}]}}) + "\n")
    ats.main(["--configs", str(tmp_path / "cfgs" / "*"), "--checkpoints", "20", "--keeps", "0.2"])
    out = capsys.readouterr().out
    assert "mass_b1.0" in out and "moved 50.0%" in out and "starved" not in out
