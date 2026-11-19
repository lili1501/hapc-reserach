"""Pick HAPC's lambda, n0, prior transform and blend on the TUNING documents (proxy metric).

Selection target: mean retained attention at the given budget, averaged over
history lengths N >= 1 and all streams. The choice is written to a JSON file
that run_experiment.py reads, so evaluation documents never influence it.

    python scripts/select_params.py --proxy results/proxy_tune/proxy_rows.csv --keep 0.2
"""

import argparse
import json
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="results/proxy_tune/proxy_rows.csv")
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--out", default="results/proxy_tune/selected_params.json")
    args = ap.parse_args()

    df = pd.read_csv(args.proxy)
    h = df[(df.method == "hapc") & (df.keep == args.keep) & (df.n_history >= 1)]
    keys = ["lam", "n0", "prior_transform", "blend"]
    table = h.groupby(keys)["retained"].mean().sort_values(ascending=False)
    best = dict(zip(keys, table.index[0]))
    best = {"lam": float(best["lam"]), "n0": float(best["n0"]), "prior_transform": best["prior_transform"],
            "blend": best["blend"], "proxy_retained": float(table.iloc[0]), "keep": args.keep,
            "n_configs": int(len(table)), "spread_best_minus_worst": float(table.iloc[0] - table.iloc[-1])}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(best, indent=2))
    print(table.head(10).to_string())
    print(json.dumps(best, indent=2))
