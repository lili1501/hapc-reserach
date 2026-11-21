"""Pick HAPC's settings by REAL accuracy on the tuning documents (D3).

Reads every setting folder made by d3_tune_acc.sbatch (results/d3/tune_acc/<setting>/squad_<order>/rows.csv),
scores HAPC on context-dependent questions at one budget and history length, averages over question orders,
and writes the best setting as JSON that run_experiment.py --params can read.

    python scripts/select_by_accuracy.py --tune results/d3/tune_acc --keep 0.2 --n-history 20
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc import analysis as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", default="results/d3/tune_acc")
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--n-history", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    table = []
    for setting in sorted(p for p in Path(args.tune).iterdir() if p.is_dir()):
        accs, n_q, cfg = [], 0, None
        for order_dir in sorted(setting.glob("squad_*")):
            if not (order_dir / "rows.csv").exists():
                continue
            rows, _ = A.load_main(order_dir)
            sub = A.restrict(rows, A.context_dependent(rows))
            h = sub[(sub.method == "hapc") & (sub.keep == args.keep) & (sub.n_history == args.n_history)]
            if len(h):
                accs.append(h.correct.mean())
                n_q += len(h)
            c = order_dir / "config.json"
            if cfg is None and c.exists():
                cfg = json.loads(c.read_text())
        if accs and cfg:
            table.append((sum(accs) / len(accs), len(accs), n_q, setting.name, cfg))
    if not table:
        sys.exit(f"no finished settings found in {args.tune}")
    table.sort(key=lambda t: -t[0])
    print(f"{'setting':28s} {'accuracy':>8s} {'orders':>6s} {'questions':>9s}")
    for acc, n_o, n_q, name, _ in table:
        print(f"{name:28s} {acc:8.3f} {n_o:6d} {n_q:9d}")
    acc, _, _, name, cfg = table[0]
    best = {k: cfg[k] for k in ("lam", "n0", "prior_transform", "blend", "prior", "allocation") if k in cfg}
    best.setdefault("prior", "expected_attention")
    best.setdefault("allocation", "uniform")
    best.update({"selected_by": "accuracy", "setting": name, "accuracy": round(acc, 4),
                 "keep": args.keep, "n_history": args.n_history})
    out = Path(args.out or Path(args.tune) / "selected_params.json")
    out.write_text(json.dumps(best, indent=2))
    print("\nselected:", json.dumps(best, indent=2), f"\nwritten to {out}")


if __name__ == "__main__":
    main()
