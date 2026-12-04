#!/usr/bin/env python
"""Week-1 tables: every method vs KVzip on context-dependent questions (95% paired bootstrap over documents).

Rows = query-agnostic baselines and HAPC-Alloc variants found in the run folders; columns = keep ratios.
Each cell: accuracy, and the difference from KVzip [95% CI]. History/probe methods are shown at each N.

Example:
  python scripts/week1_summary.py --runs "results/d4/week1_main_nq/*"
  python scripts/week1_summary.py --runs "results/d4/week1_probe_*_squad/*"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, paired_bootstrap, restrict  # noqa: E402

SKIP = {"closed_book", "full_cache"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders or quoted globs")
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--ref", default="kvzip", help="reference row, METHOD or METHOD:N (e.g. hapc:0)")
    args = ap.parse_args(argv)
    ref_m, _, ref_n = args.ref.partition(":")
    ref_n = int(ref_n or 0)

    runs = sorted({r for pat in args.runs for r in glob.glob(pat) if os.path.isfile(os.path.join(r, "rows.csv"))})
    for run in runs:
        rows, meta = load_main(run)
        rows["doc"] = rows["doc"].astype(str)
        cd = restrict(rows, context_dependent(rows))
        tag = Path(run).parent.name + "/" + Path(run).name
        n_q = cd[cd.method == "full_cache"].shape[0]
        skipped = {k for m in meta for k in (m.get("skipped_methods") or {})}
        probes = next((m.get("probe_questions") for m in meta if m.get("probe_questions")), None)
        parsed = [m.get("probe_parsed") for m in meta if m.get("probe_parsed") is not None]
        print(f"\n=== {tag}: {n_q} context-dependent questions, {cd.doc.nunique()} documents ===")
        if skipped:
            print(f"    skipped (not available for this model): {', '.join(sorted(skipped))}")
        duo = [v for m in meta for v in ((m.get("actual_compression") or {}).get("duo_attention") or {}).items()]
        if duo:
            by = {}
            for k, v in duo:
                by.setdefault(k, []).append(v)
            print("    DuoAttention actual share of cache removed (it sets its own ratio): " +
                  ", ".join(f"target keep {float(k):.0%} -> removed {100 * sum(v) / len(v):.0f}%" for k, v in sorted(by.items())))
        if parsed:
            print(f"    self-written probes: {sum(parsed) / len(parsed):.1f} parsed per document on average "
                  f"(rest padded with generic); example: {probes[:2]}")
        groups = cd[~cd.method.isin(SKIP)].groupby(["method", "n_history"])
        order = sorted(groups.groups, key=lambda k: (k != (ref_m, ref_n), k[1] > 0, k[0], k[1]))
        rlabel = "KVzip" if args.ref == "kvzip" else args.ref
        hdr = f"    {'method':28} {'N':>3} | " + " | ".join(f"{k:.0%} acc (vs {rlabel})".center(26) for k in args.keeps)
        print(hdr)
        for meth, n in order:
            cells = []
            for keep in args.keeps:
                kv = cd[(cd.method == ref_m) & (cd.n_history == ref_n) & (cd.keep == keep)].groupby("doc").correct.mean()
                x = cd[(cd.method == meth) & (cd.n_history == n) & (cd.keep == keep)].groupby("doc").correct.mean()
                if len(x) == 0:
                    cells.append(" " * 26)
                    continue
                if (meth, n) == (ref_m, ref_n):
                    cells.append(f"{100 * x.mean():5.1f}".center(26))
                else:
                    b = paired_bootstrap(x, kv)
                    cells.append(f"{100 * x.mean():5.1f} ({100 * b['diff']:+5.1f} [{100 * b['lo']:+.1f},{100 * b['hi']:+.1f}])")
            print(f"    {meth:28} {int(n):>3} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
