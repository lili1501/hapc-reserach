"""Cheap proxy experiment (no text generation): tuning, prior-blend sensitivity, hook overhead.

For each document and question stream it collects the real attention of the
history and future questions once, then scores every method/config offline:
the proxy metric is the share of the FUTURE questions' attention that lands on
the tokens a method keeps (higher = better), averaged over layers and heads.

Outputs (in --out):
  proxy_rows.csv   one row per (doc, stream, method, config, keep, N)
  overhead.csv     per document: prefill time, per-question hook time, per-question answer time
  config.json      the exact arguments

    python scripts/run_proxy.py --dataset squad --streams skewed shuffled ordered --split tune --n-docs 8
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.runner import (answer, attention_of, format_context, history_scores, load_pipeline,  # noqa: E402
                         prepare_document, _sync)
from hapc.scoring import HistoryScorer, keep_mask, protect, transform_prior  # noqa: E402
from hapc.workloads import load_documents, stream_for  # noqa: E402


def retained(scores, fut, keep, n_sink):
    m = keep_mask(protect(scores, n_sink), keep, 0)
    return float((fut * m[None]).sum(-1).mean())  # fut: (F, L, H, T), rows sum to 1


def scores_at(scorer_factory, hist, checkpoints):
    """Incrementally update one scorer and snapshot its scores at each checkpoint."""
    sc, out = scorer_factory(), {}
    for n in range(max(checkpoints) + 1):
        if n in checkpoints:
            out[n] = sc.score() if (n or sc.prior is not None) else None
        if n < len(hist):
            sc.update(hist[n])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", choices=["squad", "quality", "synthetic"], default="squad")
    ap.add_argument("--streams", nargs="+", default=["skewed", "shuffled", "ordered"])
    ap.add_argument("--split", choices=["tune", "eval"], default="tune")
    ap.add_argument("--n-docs", type=int, default=8)
    ap.add_argument("--n-future", type=int, default=20)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[0, 5, 20, 50])
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    ap.add_argument("--n0s", type=float, nargs="+", default=[2, 5, 10, 20, 50])
    ap.add_argument("--transforms", nargs="+", default=["shift", "rank", "softmax"])
    ap.add_argument("--blends", nargs="+", default=["linear", "rank"])
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--n-sink", type=int, default=4)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--synthetic-sentences", type=int, default=3000)
    ap.add_argument("--out", default="results/proxy")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    rows_path, ovh_path = out / "proxy_rows.csv", out / "overhead.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(prev["doc"], prev["stream"]))

    pipe = load_pipeline(args.model, device=args.device)
    pipe("Warm-up text.", questions=["Warm-up?"], max_new_tokens=2)  # so first timings exclude GPU start-up
    cps = sorted(set(args.checkpoints))
    need = max(cps) + args.n_future

    for stream in args.streams:
        docs = load_documents(args.dataset, args.data_dir, args.split, args.n_docs, min_questions=need,
                              stream=stream, synthetic_sentences=args.synthetic_sentences)
        for d_i, doc in enumerate(docs):
            if (doc.doc_id, stream) in done:
                continue
            t_doc = time.time()
            qs = stream_for(doc, stream, need, seed=d_i)
            hist_q, fut_q = qs[:-args.n_future], qs[-args.n_future:]
            state = prepare_document(pipe, doc, "shift")
            hist, secs = [], []
            for q in hist_q[: max(cps)]:
                a, s = attention_of(pipe, state, q, timed=True)
                hist.append(a.astype(np.float32))
                secs.append(s)
            fut = np.stack([attention_of(pipe, state, q).astype(np.float32) for q in fut_q])

            # per-question answer time with the full cache (pipeline prefills once, then answers each)
            _sync()
            t0 = time.perf_counter()
            answer(pipe, format_context(doc), fut_q[:5])
            _sync()
            ans_per_q = max(time.perf_counter() - t0 - state.prefill_seconds, 0.0) / 5
            pd.DataFrame([{"doc": doc.doc_id, "stream": stream, "context_tokens": state.context_ids.shape[1],
                           "prefill_seconds": state.prefill_seconds, "hook_seconds_per_question": float(np.mean(secs)),
                           "answer_seconds_per_question": ans_per_q}]
                         ).to_csv(ovh_path, mode="a", header=not ovh_path.exists(), index=False)

            rows = []

            def add(method, n, keep, value, **cfg):
                rows.append({"doc": doc.doc_id, "stream": stream, "method": method, "n_history": n, "keep": keep,
                             "retained": value, **cfg})

            for keep in args.keeps:  # methods that do not depend on N
                add("prior", -1, keep, retained(state.prior, fut, keep, args.n_sink))
                add("attention_oracle", -1, keep,
                    float(np.mean([retained(fut[i], fut[i:i + 1], keep, args.n_sink) for i in range(len(fut))])))

            pos = [n for n in cps if n >= 1]
            for n in pos:
                for keep in args.keeps:
                    add("first_query", n, keep, retained(history_scores("first_query", hist[:n], state.prior), fut,
                                                         keep, args.n_sink))
            for n, sc in scores_at(lambda: HistoryScorer("window", window=args.window), hist, pos).items():
                for keep in args.keeps:
                    add("snapkv_last_n", n, keep, retained(sc, fut, keep, args.n_sink), window=args.window)
            for lam in args.lams:
                for n, sc in scores_at(lambda: HistoryScorer("decay", lam=lam), hist, pos).items():
                    for keep in args.keeps:
                        add("hapc_no_prior", n, keep, retained(sc, fut, keep, args.n_sink), lam=lam)
            for tr, bl, n0 in itertools.product(args.transforms, args.blends, args.n0s):
                pr = transform_prior(state.prior_raw, tr)
                for lam in args.lams:
                    snaps = scores_at(lambda: HistoryScorer("decay", lam=lam, prior=pr, n0=n0, blend=bl), hist, cps)
                    for n, sc in snaps.items():
                        for keep in args.keeps:
                            add("hapc", n, keep, retained(sc, fut, keep, args.n_sink), lam=lam, n0=n0,
                                prior_transform=tr, blend=bl)
                snaps = scores_at(lambda: HistoryScorer("mean", prior=pr, n0=n0, blend=bl), hist, cps)
                for n, sc in snaps.items():
                    for keep in args.keeps:
                        add("hapc_no_decay", n, keep, retained(sc, fut, keep, args.n_sink), n0=n0,
                            prior_transform=tr, blend=bl)
            pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
            del state
            print(f"[{stream} {d_i + 1}/{len(docs)}] {doc.title}: {len(rows)} rows, "
                  f"hook {np.mean(secs) * 1000:.1f} ms/question, {time.time() - t_doc:.0f} s", flush=True)
