#!/usr/bin/env python
"""Accuracy by document length: does a method collapse only on long documents?

Context-dependent questions only (full cache = 100% by construction), grouped by the document's context
length in tokens. Prints, per length bucket, the number of documents / questions and each method's accuracy
at every keep ratio.

Example (is KVzip broken on long Mistral-NeMo pages?):
  python scripts/length_breakdown.py --runs "results/d4/week2_nemo12b_A_nq/*" "results/d4/week2_llama8b_A_nq/*" \
      --methods kvzip expected_attention hapc:5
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

EDGES = [0, 8_000, 16_000, 32_000, 10**9]
LABELS = ["<8K", "8-16K", "16-32K", ">32K"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["kvzip", "expected_attention", "hapc:5"],
                    help="method or method:N (history / probe count)")
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    args = ap.parse_args(argv)

    runs = sorted({r for p in args.runs for r in glob.glob(p) if os.path.isfile(os.path.join(r, "meta.jsonl"))})
    for run in runs:
        rows, meta = load_main(run)
        rows["doc"], rows["qid"] = rows["doc"].astype(str), rows["qid"].astype(str)
        cd = restrict(rows, context_dependent(rows))
        lens = {str(m["doc"]): m["context_tokens"] for m in meta}
        cd = cd.assign(bucket=pd.cut(cd.doc.map(lens), EDGES, labels=LABELS, right=False))
        print(f"\n=== {Path(run).parent.name}: {cd.doc.nunique()} documents, "
              f"median {int(pd.Series(lens).median())} tokens, max {max(lens.values())} ===")
        hdr = f"    {'length':7} {'docs':>4} {'q':>4} |"
        specs = []
        for m in args.methods:
            meth, _, n = m.partition(":")
            specs.append((meth, int(n or 0)))
            hdr += f" {m[:16]:>16} " + "/".join(f"{k:.0%}" for k in args.keeps) + " |"
        print(hdr)
        for b in LABELS:
            s = cd[cd.bucket == b]
            if s.empty:
                continue
            q = s[s.method == "full_cache"]
            line = f"    {b:7} {s.doc.nunique():4d} {len(q):4d} |"
            for meth, n in specs:
                cells = []
                for k in args.keeps:
                    x = s[(s.method == meth) & (s.n_history == n) & (s.keep == k)]
                    cells.append(f"{100 * x.correct.mean():3.0f}" if len(x) else "  -")
                line += " " * 13 + "/".join(cells) + " |"
            print(line)


if __name__ == "__main__":
    main()
