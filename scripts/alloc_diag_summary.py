#!/usr/bin/env python
"""Why do probes help on one model and not another? Two label-free and two label-based checks per run.

For each run folder (any week-1 / week-2 / week2_diag run with --allocation hapc) and keep ratio:

  moved   : share of the cache budget the probes move between heads, vs KVzip's budgets (label-free;
            from meta alloc log, HAPC at the largest probe count N, or --n).
  gini    : how uneven the per-head budgets are (KVzip's own -> after probes).
  If the run used --diagnose (week2_diag runs), also, on context-dependent questions only:
  ret     : share of (layer, head, evidence-token) entries kept, for KVzip's budgets (HAPC N=0),
            probe budgets (HAPC N) and the evidence oracle under KVzip's budgets.
  any     : share of evidence tokens kept by at least one head (same three masks).

Read with week1_summary.py on the same runs:
  evidence_oracle_alloc close to 100%  -> KVzip's head budgets are NOT the bottleneck on this model,
                                          so moving budgets has little to gain.
  evidence_oracle_alloc well below 100% -> the budgets are the bottleneck; probes should help if they
                                          move budget towards the heads that need it (ret goes up).

Example:
  python scripts/alloc_diag_summary.py --runs "results/d4/week2_diag_*/*"
  python scripts/alloc_diag_summary.py --runs "results/d4/week1_*_nq/*" "results/d4/week2_*_A_*/*" --n 5
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, restrict  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders or quoted globs")
    ap.add_argument("--n", type=int, default=None, help="probe / history count to report (default: largest)")
    args = ap.parse_args(argv)

    runs = sorted({r for pat in args.runs for r in glob.glob(pat) if os.path.isfile(os.path.join(r, "meta.jsonl"))})
    for run in runs:
        rows, meta = load_main(run)
        logs = pd.DataFrame([dict(r, doc=m["doc"]) for m in meta for r in ((m.get("alloc") or {}).get("log") or [])])
        tag = Path(run).parent.name + "/" + Path(run).name
        if logs.empty:
            print(f"\n=== {tag}: no HAPC-Alloc log (not an --allocation hapc run)")
            continue
        logs = logs[logs.method == "hapc"]
        n = args.n if args.n is not None else int(logs.n_history.max())
        lg = logs[logs.n_history == n]
        print(f"\n=== {tag}: HAPC at N={n}, {lg.doc.nunique()} documents ===")

        diag = None
        if any(m.get("diag") for m in meta):
            rows["doc"], rows["qid"] = rows["doc"].astype(str), rows["qid"].astype(str)
            cd = restrict(rows, context_dependent(rows))
            pairs = set(zip(cd.doc, cd.qid))
            diag = pd.DataFrame([dict(r, doc=str(m["doc"]), qid=str(r["qid"])) for m in meta for r in (m.get("diag") or [])])
            diag = diag[[(d, q) in pairs for d, q in zip(diag.doc, diag.qid)]]
        masks = [("KVzip budgets", "hapc", 0), (f"probes N={n}", "hapc", n), ("evid. oracle", "evidence_oracle_alloc", 0)]
        hdr = f"    {'keep':>5} | {'moved':>6} | {'gini KVzip->probes':>18}"
        if diag is not None and len(diag):
            hdr += " | " + " | ".join(f"{lbl:>13} ret/any" for lbl, _, _ in masks)
        print(hdr)
        for keep in sorted(lg.keep.unique()):
            s = lg[lg.keep == keep]
            line = f"    {keep:5.0%} | {100 * s.moved_share.mean():5.1f}% | {s.gini_prior.mean():8.3f} -> {s.gini.mean():.3f}"
            if diag is not None and len(diag):
                for _, meth, nn in masks:
                    d = diag[(diag.method == meth) & (diag.n_history == nn) & (diag.keep == keep)]
                    line += (f" | {100 * d.retention.mean():12.1f}% /{100 * d.retention_any_head.mean():5.1f}%"
                             if len(d) else " | " + " " * 21)
            print(line)


if __name__ == "__main__":
    main()
