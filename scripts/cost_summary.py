#!/usr/bin/env python
"""One-time cost of probes vs KVzip, and memory saved, per run (from meta.jsonl; no GPU).

Per document (median over documents): context length, prefill time, KVzip scoring time, time to run N probe
questions over the cache, probe overhead relative to prefill + KVzip, full KV-cache size and the size kept at
each keep ratio. Timings come from the same B200 runs as the accuracy numbers.

    python scripts/cost_summary.py --runs "results/d4/week1_main_*/*" "results/d4/week2_*_A_*/*" --n 5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5, help="number of probe questions")
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    args = ap.parse_args(argv)
    runs = sorted({r for p in args.runs for r in glob.glob(p) if os.path.isfile(os.path.join(r, "meta.jsonl"))})
    print(f"{'run':38} {'docs':>4} {'tokens':>7} {'prefill s':>9} {'KVzip s':>8} {'probes s':>8} "
          f"{'overhead':>8} {'full KV GB':>10} | " + " ".join(f"kept@{k:.0%} GB" for k in args.keeps))
    for run in runs:
        meta = [json.loads(line) for line in open(os.path.join(run, "meta.jsonl"))]
        meta = [m for m in meta if m.get("attn_seconds") is not None]
        if not meta:
            continue
        tok = np.array([m["context_tokens"] for m in meta], float)
        pre = np.array([m["prefill_seconds"] for m in meta], float)
        kvz = np.array([m.get("prior_seconds") or 0.0 for m in meta], float)
        prb = np.array([sum((m["attn_seconds"] or [])[: args.n]) for m in meta], float)
        gb = np.array([m["kv_bytes_per_token"] for m in meta], float) * tok / 1e9
        over = prb / np.maximum(pre + kvz, 1e-9)
        tag = f"{Path(run).parent.name}"[:38]
        print(f"{tag:38} {len(meta):4d} {np.median(tok):7.0f} {np.median(pre):9.2f} {np.median(kvz):8.2f} "
              f"{np.median(prb):8.2f} {100 * np.median(over):7.0f}% {np.median(gb):10.2f} | "
              + " ".join(f"{np.median(gb) * k:11.2f}" for k in args.keeps))


if __name__ == "__main__":
    main()
