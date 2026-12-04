#!/usr/bin/env python
"""Summarise HAPC-Alloc tuning runs: accuracy gain over KVzip + how uneven the budgets got.

Each config folder (e.g. results/d4/alloc_tune/mass_b0.25) holds one run folder per order
(squad_skewed, nq_shuffled_seed1, ...). Context-dependent questions only; each (document, order)
pair is one unit of the 95% paired bootstrap, as in D3.

Budget columns (from meta.jsonl, keep 20%, largest N): starved = share of heads left with
(almost) only the sink tokens; min = smallest head budget as a share of its KVzip budget.

Example:
  python scripts/alloc_tune_summary.py --configs "results/d4/alloc_tune/*" --checkpoints 20 50
  python scripts/alloc_tune_summary.py --configs "results/d4/alloc_tune_nq/*" --checkpoints 10 20
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, paired_bootstrap, per_doc, restrict  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", required=True, help='glob of config folders, quoted')
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--method", default="hapc", help="history method to compare with KVzip (hapc, alloc_only, ...)")
    ap.add_argument("--unit", choices=["doc", "doc_order"], default="doc",
                    help="bootstrap unit: doc (orders of one document pooled; use for the paper) or doc_order")
    args = ap.parse_args(argv)

    for cfg in sorted(glob.glob(args.configs)):
        runs = sorted(d for d in glob.glob(cfg + "/*") if os.path.isfile(os.path.join(d, "rows.csv")))
        if not runs:
            continue
        parts, stats = [], []
        for run in runs:
            rows, meta = load_main(run)
            rows["doc"] = rows["doc"].astype(str)
            if args.unit == "doc_order":
                rows["doc"] = rows["doc"] + "|" + os.path.basename(run)
            parts.append(restrict(rows, context_dependent(rows)))
            for m in meta:
                for r in ((m.get("alloc") or {}).get("log") or []):
                    if abs(r["keep"] - 0.2) < 1e-9 and r["n_history"] == max(args.checkpoints):
                        stats.append(r)
        cd = pd.concat(parts)
        line = f"{os.path.basename(cfg):16} [{args.method}, unit={args.unit}] ({len(runs)} runs)"
        for keep in args.keeps:
            kv = per_doc(cd, "kvzip", keep, 0)
            for n in args.checkpoints:
                h = per_doc(cd, args.method, keep, n)
                if len(h) == 0:
                    continue
                b = paired_bootstrap(h, kv)
                line += f" | {keep:.0%} N={n}: {100 * b['diff']:+5.1f} [{100 * b['lo']:+.1f},{100 * b['hi']:+.1f}]"
        if stats:
            st = pd.DataFrame(stats)
            # round-1 runs predate the head-budget stats: show only what the log has
            extra = f" || keep20% N={max(args.checkpoints)}:"
            if "starved_share" in st:
                extra += f" starved {100 * st.starved_share.mean():4.1f}%"
            if "min_ratio" in st:
                extra += f" min {st.min_ratio.mean():.2f}x"
            if "moved_share" in st:
                extra += f" moved {100 * st.moved_share.mean():4.1f}%"
            line += extra
        print(line)


if __name__ == "__main__":
    main()
