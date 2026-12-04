#!/usr/bin/env python
"""RULER accuracy per task (context-dependent questions; full cache = 100% by construction).

    python scripts/ruler_breakdown.py --runs "results/d4/final_*_ruler4k/*" --methods kvzip hapc:5 headkv_p0.5 taskpress
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, restrict  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["kvzip", "expected_attention", "hapc:5", "headkv_p0.5", "taskpress"])
    ap.add_argument("--keep", type=float, default=0.2)
    args = ap.parse_args(argv)
    runs = sorted({r for p in args.runs for r in glob.glob(p) if os.path.isfile(os.path.join(r, "meta.jsonl"))})
    for run in runs:
        rows, _ = load_main(run)
        rows["doc"], rows["qid"] = rows["doc"].astype(str), rows["qid"].astype(str)
        cd = restrict(rows, context_dependent(rows))
        cd["task"] = [re.sub(r"^ruler\d+_(.*)_\d+$", r"\1", d) for d in cd.doc]
        n_all = rows[rows.method == "full_cache"].doc.nunique()
        print(f"\n=== {Path(run).parent.name}: {cd.doc.nunique()} of {n_all} examples context-dependent, keep {args.keep:.0%} ===")
        print(f"    {'task':16} {'n':>4} | " + " ".join(f"{m[:13]:>13}" for m in args.methods))
        for task in sorted(cd.task.unique()) + ["ALL"]:
            s = cd if task == "ALL" else cd[cd.task == task]
            cells = []
            for m in args.methods:
                meth, _, n = m.partition(":")
                x = s[(s.method == meth) & (s.n_history == int(n or 0)) & (s.keep == args.keep)]
                cells.append(f"{100 * x.correct.mean():13.1f}" if len(x) else " " * 13)
            print(f"    {task:16} {s[s.method == 'full_cache'].doc.nunique():4d} | " + " ".join(cells))


if __name__ == "__main__":
    main()
