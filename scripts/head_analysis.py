#!/usr/bin/env python
"""Which heads do probes fund? KVzip's vs the probes' per-head budget shares, against retrieval heads.

Needs runs made with --log-shares (meta "hist_shares": probe-only shares and "kvzip_<keep>" shares) and the
model's retrieval scores from scripts/build_retrieval_heads.py. Per run and keep ratio (mean over documents):
  rho(KVzip, retr) / rho(probes, retr) : Spearman correlation of each head's budget share with its retrieval score
  top-10% retr. heads get              : share of the whole budget that the 10% strongest retrieval heads receive
  probes move budget to retrieval heads if the probe numbers are higher than KVzip's.

    python scripts/head_analysis.py --runs "results/d4/final_llama8b_nq/*" --retrieval results/heads/Llama-3.1-8B-Instruct_retrieval.npy
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--retrieval", required=True, help=".npy (layers x kv_heads)")
    args = ap.parse_args(argv)
    r = np.load(args.retrieval).ravel()
    top = r >= np.quantile(r, 0.9)
    runs = sorted({x for p in args.runs for x in glob.glob(p) if os.path.isfile(os.path.join(x, "meta.jsonl"))})
    for run in runs:
        acc = {}
        for line in open(os.path.join(run, "meta.jsonl")):
            sh = json.loads(line).get("hist_shares") or {}
            for k, v in sh.items():
                if k.startswith("kvzip_"):
                    continue
                kv = sh.get(f"kvzip_{k}")
                if kv is None:
                    continue
                p, q = np.asarray(v, float).ravel(), np.asarray(kv, float).ravel()
                if p.size != r.size:
                    raise SystemExit(f"shape mismatch: shares {p.size} vs retrieval {r.size}")
                acc.setdefault(k, []).append((spearman(q, r), spearman(p, r), q[top].sum(), p[top].sum()))
        if not acc:
            print(f"{run}: no hist_shares with KVzip shares (run with --log-shares and the current runner)")
            continue
        print(f"\n=== {Path(run).parent.name}: {len(next(iter(acc.values())))} documents ===")
        print(f"    {'keep':>5} | {'rho KVzip,retr':>14} {'rho probes,retr':>15} | top-10% retr. heads get: KVzip  probes")
        for k in sorted(acc, key=float):
            a = np.array(acc[k])
            print(f"    {float(k):5.0%} | {a[:, 0].mean():14.2f} {a[:, 1].mean():15.2f} | "
                  f"{100 * a[:, 2].mean():27.1f}% {100 * a[:, 3].mean():6.1f}%")


if __name__ == "__main__":
    main()
