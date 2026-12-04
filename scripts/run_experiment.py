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
    ap.add_argument("--dataset", choices=["squad", "quality", "synthetic", "nq", "ruler"], default="squad")
    ap.add_argument("--ruler-len", type=int, default=4096, choices=[4096, 8192, 16384])
    ap.add_argument("--ruler-per-task", type=int, default=20, help="RULER examples per task (13 tasks)")
    ap.add_argument("--head-scores", default=None,
                    help="retrieval-head scores (.npy, layers x kv_heads) from scripts/build_retrieval_heads.py; "
                         "adds the HeadKV baseline (headkv_p<pool>: HeadKV budgets + KVzip tokens)")
    ap.add_argument("--headkv-pools", type=float, nargs="+", default=[0.2, 0.5, 0.8],
                    help="HeadKV: share of the total budget redistributed by head score (rest split equally)")
    ap.add_argument("--prior-alloc", choices=["global", "adakv"], default="global",
                    help="base method's own per-head split: global = KVzip-style ranking over the whole cache, "
                         "adakv = AdaKV (equal share per layer, heads compete inside a layer, 20%% safeguard)")
    ap.add_argument("--beyondrag", action="store_true",
                    help="adds Beyond-RAG baselines (beyondrag_zs / beyondrag_fs): task prompt (+ few-shot QA pairs) "
                         "after the context, its attention picks the tokens, equal budget per head")
    ap.add_argument("--taskpress", action="store_true",
                    help="adds the TaskPress-style baseline: task-guide attention x value outlier size, equal budgets")
    ap.add_argument("--nq-docs", default=None, help="NQ workload file from scripts/build_nq_workload.py")
    ap.add_argument("--stream", choices=["skewed", "shuffled", "ordered", "controlled"], default="skewed")
    ap.add_argument("--stream-seed", type=int, default=0,
                    help="extra seed for the question order (0 = D2/D3 orders); use 1, 2, ... to pool more orders")
    ap.add_argument("--repeat-rate", type=float, default=None,
                    help="controlled stream: share of future questions whose answer sentence was asked before")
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
    ap.add_argument("--allocation", choices=["uniform", "prior", "hapc"], default="uniform",
                    help="uniform = same share per head (default); prior = per-head budgets from the prior's "
                         "global ranking, as KVzip does; hapc = HAPC-Alloc (history also moves those budgets)")
    ap.add_argument("--alloc-beta", type=float, default=0.5, help="HAPC-Alloc: max weight of history on budgets")
    ap.add_argument("--alloc-n0", type=float, default=5.0, help="HAPC-Alloc: beta_n = beta * n / (n + n0)")
    ap.add_argument("--alloc-mode", choices=["mass", "coverage"], default="mass")
    ap.add_argument("--alloc-floor", type=float, default=0.0,
                    help="HAPC-Alloc: every head keeps >= this share of its KVzip budget (0 = no floor)")
    ap.add_argument("--alloc-source", choices=["history", "profile"], default="history",
                    help="HAPC-Alloc budgets from this document's history (default) or a fixed head profile")
    ap.add_argument("--head-profile", default=None, help="JSON from scripts/build_head_profile.py")
    ap.add_argument("--pseudo-history", choices=["generic", "generic_b", "task", "self"], default=None,
                    help="use probe questions instead of real past questions: generic / generic_b (fixed templates), "
                         "task (one task description), self (the model writes its own questions)")
    ap.add_argument("--log-shares", action="store_true",
                    help="log the per-head budget shares history alone would give (for build_head_profile.py)")
    ap.add_argument("--hf-name", default=None,
                    help="Hugging Face id of the local model (e.g. meta-llama/Llama-3.1-8B-Instruct); lets KVzap and "
                         "DuoAttention find their per-model weights")
    ap.add_argument("--max-context-tokens", type=int, default=None,
                    help="skip documents longer than this (e.g. 30000 for Mistral-7B's 32K window)")
    ap.add_argument("--oracle-alloc", action="store_true",
                    help="also run evidence/attention oracles under KVzip's per-head budgets (diagnostic)")
    ap.add_argument("--diagnose", action="store_true",
                    help="log, per future question, the share of its evidence tokens each mask keeps")
    ap.add_argument("--leak-control", action="store_true",
                    help="also answer each question with the full cache but its evidence and every copy of the "
                         "answer hidden (method context_removed): right answers then come from the model's memory")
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

    tag = f"{args.dataset}_{args.stream}"
    if args.stream == "controlled":
        tag += f"_rate{args.repeat_rate}"
    if args.stream_seed:
        tag += f"_seed{args.stream_seed}"
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    rows_path, meta_path = out / "rows.csv", out / "meta.jsonl"
    done = set(pd.read_csv(rows_path)["doc"]) if rows_path.exists() else set()

    pipe = load_pipeline(args.model, device=args.device)
    pipe("Warm-up text.", questions=["Warm-up?"], max_new_tokens=2)  # so first timings exclude GPU start-up
    # RULER has one question per context: probes replace history, so only the future question is needed
    need = args.n_future if args.dataset == "ruler" else max(args.checkpoints) + args.n_future
    docs = load_documents(args.dataset, args.data_dir, args.split, args.n_docs, min_questions=need,
                          stream=args.stream, synthetic_sentences=args.synthetic_sentences, nq_docs=args.nq_docs,
                          ruler_len=args.ruler_len, ruler_per_task=args.ruler_per_task)
    head_scores = None
    if args.head_scores:
        import numpy as np
        head_scores = np.load(args.head_scores)
    skipped = []
    head_profile = None
    if args.alloc_source == "profile":
        import numpy as np
        if not args.head_profile:
            raise SystemExit("--alloc-source profile needs --head-profile <json>")
        prof = json.loads(Path(args.head_profile).read_text())
        head_profile = {float(k): np.asarray(v) for k, v in prof["shares"].items()}
        missing = [k for k in args.keeps if k not in head_profile]
        if missing:
            raise SystemExit(f"head profile has no shares for keep ratios {missing}")
    for d_i, doc in enumerate(docs):
        if doc.doc_id in done:
            continue
        t0 = time.time()
        stream = stream_for(doc, args.stream, need, seed=d_i + 1000 * args.stream_seed,
                            repeat_rate=args.repeat_rate, n_future=args.n_future)
        if args.max_context_tokens:
            from hapc.runner import format_context
            n_tok = len(pipe.tokenizer(format_context(doc), add_special_tokens=False)["input_ids"])
            if n_tok > args.max_context_tokens:
                print(f"[{d_i + 1}/{len(docs)}] {doc.title}: skipped ({n_tok} tokens > {args.max_context_tokens})", flush=True)
                with open(out / "skipped.txt", "a") as f:
                    f.write(f"{doc.doc_id}\ttoo_long\t{n_tok}\n")
                continue
        if stream is None:   # controlled stream: this document cannot support the requested repeat rate
            skipped.append(doc.doc_id)
            print(f"[{d_i + 1}/{len(docs)}] {doc.title}: skipped (cannot reach repeat rate {args.repeat_rate})", flush=True)
            with open(out / "skipped.txt", "a") as f:
                f.write(doc.doc_id + "\n")
            continue
        rows, meta = run_document(
            pipe, doc, stream, n_future=args.n_future, checkpoints=tuple(args.checkpoints),
            keep_ratios=tuple(args.keeps), history_methods=tuple(args.history_methods),
            agnostic_methods=tuple(args.agnostic), oracle=not args.no_oracles,
            evidence_oracle=not args.no_oracles, lam=args.lam, n0=args.n0, blend=args.blend,
            prior_transform=args.prior_transform, max_new_tokens=args.max_new_tokens, prior=args.prior,
            allocation=args.allocation, alloc_beta=args.alloc_beta, alloc_n0=args.alloc_n0, alloc_mode=args.alloc_mode,
            alloc_floor=args.alloc_floor, hf_name=args.hf_name, alloc_source=args.alloc_source, head_profile=head_profile,
            pseudo_history=args.pseudo_history, log_shares=args.log_shares,
            oracle_alloc=args.oracle_alloc, diagnose=args.diagnose, leak_control=args.leak_control,
            head_scores=head_scores, headkv_pools=tuple(args.headkv_pools), taskpress=args.taskpress,
            beyondrag=args.beyondrag, prior_alloc=args.prior_alloc)
        for r in rows:
            r["stream"] = args.stream
        pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
        meta["stream"] = args.stream
        meta["stream_seed"] = args.stream_seed
        if args.stream == "controlled":
            from hapc.repeat_streams import evidence_key
            hist_keys = {evidence_key(q) for q in stream[:-args.n_future]}
            meta["repeat_rate_target"] = args.repeat_rate
            meta["repeat_rate_achieved"] = sum(evidence_key(q) in hist_keys for q in stream[-args.n_future:]) / args.n_future
        with open(meta_path, "a") as f:
            f.write(json.dumps(meta) + "\n")
        df = pd.DataFrame(rows)
        hp = df[(df.method == "hapc") & (df.keep == min(args.keeps))]["correct"].mean()
        print(f"[{d_i + 1}/{len(docs)}] {doc.title}: {len(rows)} rows, full {df[df.method == 'full_cache'].correct.mean():.2f}, "
              f"HAPC@{min(args.keeps)} {hp:.2f}, {time.time() - t0:.0f} s", flush=True)
