"""Main experiment with real answers: HAPC vs. all baselines on reused compressed caches.

For every evaluation document: closed-book and full-cache answers, query-agnostic
presses, history methods at each N, and both oracles, all graded on the same
future questions. Results are appended per document (safe to resume).

Outputs (in --out):
  rows.csv      one row per (doc, method, keep, N, future question)
  meta.jsonl    per document: history regions (for popular vs. rare), timings, context length
  config.json   arguments plus the tuned HAPC parameters used

    python scripts/run_experiment.py --dataset squad --stream skewed --n-docs 10 \
        --params results/proxy_tune/selected_params.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.runner import HISTORY_METHODS, load_pipeline, run_document  # noqa: E402
from hapc.workloads import load_documents, stream_for  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", choices=["squad", "quality", "synthetic"], default="squad")
    ap.add_argument("--stream", choices=["skewed", "shuffled", "ordered"], default="skewed")
    ap.add_argument("--split", choices=["tune", "eval"], default="eval")
    ap.add_argument("--n-docs", type=int, default=10)
    ap.add_argument("--n-future", type=int, default=20)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[0, 20])
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--agnostic", nargs="*", default=["streaming_llm", "expected_attention", "kvzip"])
    ap.add_argument("--history-methods", nargs="*", default=list(HISTORY_METHODS))
    ap.add_argument("--params", default=None, help="JSON from select_params.py (lam, n0, prior_transform, blend)")
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--n0", type=float, default=10.0)
    ap.add_argument("--prior-transform", default="shift")
    ap.add_argument("--blend", default="linear")
    ap.add_argument("--prior", choices=["expected_attention", "kvzip"], default="expected_attention",
                    help="HAPC's starting guess (prior); default keeps the Deliverable 2 behaviour")
    ap.add_argument("--allocation", choices=["uniform", "prior"], default="uniform",
                    help="uniform = same share per head (default); prior = per-head budgets from the prior's "
                         "global ranking, as KVzip does")
    ap.add_argument("--no-oracles", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--synthetic-sentences", type=int, default=3000)
    ap.add_argument("--out", default="results/main")
    args = ap.parse_args()

    if args.params and Path(args.params).exists():
        p = json.loads(Path(args.params).read_text())
        args.lam, args.n0, args.prior_transform, args.blend = p["lam"], p["n0"], p["prior_transform"], p["blend"]
        if "prior" in p and "--prior" not in sys.argv:
            args.prior = p["prior"]
        if "allocation" in p and "--allocation" not in sys.argv:
            args.allocation = p["allocation"]
        print(f"using tuned parameters from {args.params}: {p}")

    out = Path(args.out) / f"{args.dataset}_{args.stream}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    rows_path, meta_path = out / "rows.csv", out / "meta.jsonl"
    done = set(pd.read_csv(rows_path)["doc"]) if rows_path.exists() else set()

    pipe = load_pipeline(args.model, device=args.device)
    pipe("Warm-up text.", questions=["Warm-up?"], max_new_tokens=2)  # so first timings exclude GPU start-up
    need = max(args.checkpoints) + args.n_future
    docs = load_documents(args.dataset, args.data_dir, args.split, args.n_docs, min_questions=need,
                          stream=args.stream, synthetic_sentences=args.synthetic_sentences)
    for d_i, doc in enumerate(docs):
        if doc.doc_id in done:
            continue
        t0 = time.time()
        stream = stream_for(doc, args.stream, need, seed=d_i)
        rows, meta = run_document(
            pipe, doc, stream, n_future=args.n_future, checkpoints=tuple(args.checkpoints),
            keep_ratios=tuple(args.keeps), history_methods=tuple(args.history_methods),
            agnostic_methods=tuple(args.agnostic), oracle=not args.no_oracles,
            evidence_oracle=not args.no_oracles, lam=args.lam, n0=args.n0, blend=args.blend,
            prior_transform=args.prior_transform, max_new_tokens=args.max_new_tokens, prior=args.prior,
            allocation=args.allocation)
        for r in rows:
            r["stream"] = args.stream
        pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
        meta["stream"] = args.stream
        with open(meta_path, "a") as f:
            f.write(json.dumps(meta) + "\n")
        df = pd.DataFrame(rows)
        hp = df[(df.method == "hapc") & (df.keep == min(args.keeps))]["correct"].mean()
        print(f"[{d_i + 1}/{len(docs)}] {doc.title}: {len(rows)} rows, full {df[df.method == 'full_cache'].correct.mean():.2f}, "
              f"HAPC@{min(args.keeps)} {hp:.2f}, {time.time() - t0:.0f} s", flush=True)
