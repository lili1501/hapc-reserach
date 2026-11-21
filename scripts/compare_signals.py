"""Compare history signals (question vs answer attention) against KVzip on the answer-signal runs.

    python scripts/compare_signals.py --results results/d3/answer_signal
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc import analysis as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/d3/answer_signal")
args = ap.parse_args()
subs = []
for d in sorted(Path(args.results).glob("squad_*")):
    rows, _ = A.load_main(d)
    s = A.restrict(rows, A.context_dependent(rows))
    s["doc"] = d.name + ":" + s["doc"].astype(str)
    subs.append(s)
P = pd.concat(subs)
methods = [m for m in ["hapc", "hapc_ans", "hapc_qa", "hapc_no_prior_ans"] if m in set(P.method)]
print(f"context-dependent questions per setting: {len(P[(P.method == 'kvzip') & (P.keep == 0.2)])}")
for k in sorted(P[P.method == "kvzip"].keep.unique()):
    kv = P[(P.method == "kvzip") & (P.keep == k)].correct.mean()
    print(f"\nkeep {k:.1f}: KVzip {kv*100:.1f}")
    for n in sorted(P[P.method == "hapc"].n_history.unique()):
        if n == 0:
            continue
        parts = []
        for m in methods:
            x = P[(P.method == m) & (P.keep == k) & (P.n_history == n)]
            if not len(x):
                continue
            r = A.paired_bootstrap(A.per_doc(P, m, k, n), A.per_doc(P, "kvzip", k, 0))
            star = "*" if r["lo"] > 0 or r["hi"] < 0 else ""
            parts.append(f"{m} {x.correct.mean()*100:.1f} ({r['diff']*100:+.1f}{star})")
        print(f"  N={n}: " + " | ".join(parts))
