#!/usr/bin/env python
"""How often do future questions reuse what past questions asked about? (NQ)

Same idea as scripts/history_ceiling.py on SQuAD: for each document, the first
N questions are history and the next F are future. For every future question
we check whether, among the history questions,

  evidence   - the same answer sentence was already asked about
  paragraph  - the same paragraph (region) was already asked about
  answer     - the same gold answer string already appeared
  duplicate  - the exact same question text was already asked
               (an answer cache would catch these, so they are reported apart)
  paraphrase - evidence repeat that is NOT a duplicate question
               (the repeats only KV compression can exploit)

Orders:
  shuffled - random order of the page's real questions. On NQ this already
             follows real popularity, because the questions are real queries.
  ordered  - sorted by position in the page (topic drift, worst case).

Reports the mean over documents (per-document share averaged over seeds) with a
95% bootstrap interval over documents, for the tuning split, the evaluation
split, and all documents.

Example:
  python scripts/nq_repeat_share.py --docs $NQ_DIR/nq_docs.jsonl \
      --history 20 50 --future 20 --seeds 5 --out results/nq/repeat_share
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import string
from pathlib import Path

METRICS = ("evidence", "paragraph", "answer", "duplicate", "paraphrase")


def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def load_docs(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_docs(docs, n_tune: int = 10, seed: int = 0):
    """Same convention as workloads.load_documents: shuffle with seed, first n_tune = tuning."""
    docs = sorted(docs, key=lambda d: d["doc_id"])
    random.Random(seed).shuffle(docs)
    return docs[:n_tune], docs[n_tune:]


def order_questions(qs, order: str, seed: int):
    qs = list(qs)
    if order == "shuffled":
        random.Random(seed).shuffle(qs)
    elif order == "ordered":
        random.Random(seed).shuffle(qs)                 # random tie-break
        qs.sort(key=lambda q: q["evidence"][0])
    else:
        raise ValueError(order)
    return qs


def repeat_flags(history, future):
    ev = {tuple(q["evidence"]) for q in history}
    reg = {q["region"] for q in history}
    ans = {_norm(a) for q in history for a in q["answers"]}
    qtext = {_norm(q["question"]) for q in history}
    out = []
    for q in future:
        e = tuple(q["evidence"]) in ev
        d = _norm(q["question"]) in qtext
        out.append({
            "evidence": e,
            "paragraph": q["region"] in reg,
            "answer": any(_norm(a) in ans for a in q["answers"]),
            "duplicate": d,
            "paraphrase": e and not d,
        })
    return out


def doc_shares(doc, n_hist: int, n_future: int, order: str, seeds: int):
    qs = doc["questions"]
    if len(qs) < n_hist + n_future:
        return None
    acc = {m: 0.0 for m in METRICS}
    for s in range(seeds):
        oq = order_questions(qs, order, s)
        flags = repeat_flags(oq[:n_hist], oq[n_hist:n_hist + n_future])
        for m in METRICS:
            acc[m] += sum(f[m] for f in flags) / len(flags)
    return {m: v / seeds for m, v in acc.items()}


def bootstrap_ci(xs, reps: int = 5000, seed: int = 0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--history", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--future", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--orders", nargs="+", default=["shuffled", "ordered"])
    ap.add_argument("--n-tune", type=int, default=10)
    ap.add_argument("--max-eval-docs", type=int, default=None, help="e.g. 50 to match the SQuAD runs")
    ap.add_argument("--out", default="results/nq/repeat_share")
    args = ap.parse_args(argv)

    docs = load_docs(args.docs)
    tune, evald = split_docs(docs, args.n_tune)
    if args.max_eval_docs:
        evald = evald[:args.max_eval_docs]
    splits = {"tune": tune, "eval": evald, "all": tune + evald}

    rows, per_doc = [], []
    for split, ds in splits.items():
        for order in args.orders:
            for n in args.history:
                shares = []
                for d in ds:
                    r = doc_shares(d, n, args.future, order, args.seeds)
                    if r is not None:
                        shares.append(r)
                        if split != "all":
                            per_doc.append({"split": split, "doc_id": d["doc_id"], "order": order,
                                            "N": n, "n_questions": len(d["questions"]), **r})
                row = {"split": split, "order": order, "N": n, "F": args.future, "docs": len(shares)}
                for m in METRICS:
                    xs = [s[m] for s in shares]
                    row[m] = sum(xs) / len(xs) if xs else float("nan")
                    row[m + "_ci"] = bootstrap_ci(xs)
                rows.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    with open(out / "per_doc.csv", "w", newline="") as f:
        if per_doc:
            w = csv.DictWriter(f, fieldnames=list(per_doc[0].keys()))
            w.writeheader()
            w.writerows(per_doc)

    nq = sorted((len(d["questions"]) for d in docs), reverse=True)
    print(f"documents: {len(docs)} (tune {len(tune)}, eval {len(evald)}); "
          f"questions/doc: max {nq[0] if nq else 0}, median {nq[len(nq) // 2] if nq else 0}")
    hdr = f"{'split':5} {'order':9} {'N':>3} {'docs':>4} | " + " | ".join(f"{m:>18}" for m in METRICS)
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cells = " | ".join(f"{100 * r[m]:5.1f} [{100 * r[m + '_ci'][0]:4.1f},{100 * r[m + '_ci'][1]:5.1f}]"
                           for m in METRICS)
        print(f"{r['split']:5} {r['order']:9} {r['N']:>3} {r['docs']:>4} | {cells}")
    print(f"\nSQuAD reference (history_ceiling.py, 50 eval docs): evidence repeat "
          f"shuffled 6.3% / 14.5%, skewed 10.2% / 24.0% (N=20 / 50).")
    print(f"wrote {out / 'summary.json'} and {out / 'per_doc.csv'}")


if __name__ == "__main__":
    main()
