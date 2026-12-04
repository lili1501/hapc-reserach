#!/usr/bin/env python
"""Average the per-head budget shares logged on TUNING documents into one fixed head profile.

The profile is document-independent: the same per-head shares are used for every evaluation
document (`--alloc-source profile --head-profile <json>`). It plays the role of HeadKV-style
offline head importance, but is learned from real QA attention instead of needle tests.

Input: run folders made with --log-shares (meta.jsonl has "hist_shares": {keep: [[...]]}).

Example:
  python scripts/build_head_profile.py --runs results/d4/profile_tune_nq/* --out results/d4/head_profile_nq.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    runs = sorted({r for pat in args.runs for r in glob.glob(pat)})
    acc: dict[str, list] = {}
    docs = set()
    for run in runs:
        meta = Path(run) / "meta.jsonl"
        if not meta.exists():
            continue
        for line in open(meta):
            m = json.loads(line)
            for keep, sh in (m.get("hist_shares") or {}).items():
                if keep.startswith("kvzip_"):   # KVzip's own shares, logged for head_analysis.py
                    continue
                acc.setdefault(keep, []).append(np.asarray(sh, dtype=np.float64))
                docs.add(m["doc"])
    if not acc:
        raise SystemExit("no hist_shares found - were the runs made with --log-shares?")
    shares = {}
    for keep, lst in sorted(acc.items(), key=lambda kv: float(kv[0])):
        shapes = {a.shape for a in lst}
        if len(shapes) != 1:
            raise SystemExit(f"inconsistent shapes for keep {keep}: {shapes}")
        mean = np.mean(lst, axis=0)
        shares[keep] = (mean / mean.sum()).tolist()
        print(f"keep {float(keep):.0%}: averaged {len(lst)} (document, order) profiles, shape {mean.shape}, "
              f"largest head share {mean.max() / mean.sum():.4f}, smallest {mean.min() / mean.sum():.5f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"shares": shares, "n_documents": len(docs), "runs": runs}))
    print(f"wrote {args.out} ({len(docs)} documents)")


if __name__ == "__main__":
    main()
