#!/usr/bin/env python
"""Closed-book filter + repeat share on the questions we actually grade (NQ runs).

Reads one or more run folders written by run_experiment.py (rows.csv, meta.jsonl)
and the NQ workload file. Reports:

1. Filter shares over all graded future questions: closed-book correct (the model
   already knows the answer), full-cache correct, and CONTEXT-DEPENDENT
   (wrong closed-book, right with the full document) - the pre-registered rule.
2. Repeat share of the first N history questions for (a) all future questions and
   (b) context-dependent future questions only. (b) is the number the paper reports:
   popular facts are the most likely to be memorized, so (b) may be lower than (a).
   History is always the full real stream (memorized questions included).

Example:
  python scripts/nq_cd_repeat.py --runs results/d4/nq_first/nq_shuffled results/d4/nq_first/nq_shuffled_seed1 \
      --nq-docs $NQ_DIR/nq_docs_relaxed_q30.jsonl --history 10 20
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent  # noqa: E402


def _norm(s: str) -> str:
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _boot(xs, reps=5000, seed=0):
    xs = np.asarray([x for x in xs if x == x], dtype=float)
    if len(xs) == 0:
        return float("nan"), float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(xs, size=(reps, len(xs))).mean(1)
    return float(xs.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--nq-docs", required=True)
    ap.add_argument("--history", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--out", default=None, help="optional JSON summary path")
    args = ap.parse_args(argv)

    qinfo = {}
    with open(args.nq_docs, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            for q in d["questions"]:
                qinfo[(f"nq-{d['doc_id']}", q["qid"])] = q

    per_doc_rows, filt = [], []
    for run in args.runs:
        run = Path(run)
        rows = pd.read_csv(run / "rows.csv", dtype={"qid": str})
        cd = context_dependent(rows)
        cd["run"] = run.name
        filt.append(cd)
        cd_set = {(r.doc, str(r.qid)) for r in cd.itertuples() if r.context_dependent}
        for line in open(run / "meta.jsonl"):
            m = json.loads(line)
            doc = m["doc"]
            hist_all = [str(q) for q in m["history_qids"]]
            fut = [str(q) for q in m["future_qids"]]
            for n in args.history:
                if n > len(hist_all):
                    continue
                hist = [qinfo[(doc, q)] for q in hist_all[:n]]
                ev = {tuple(q["evidence"]) for q in hist}
                reg = {q["region"] for q in hist}
                txt = {_norm(q["question"]) for q in hist}
                ans = {_norm(a) for q in hist for a in q["answers"]}
                for subset in ("all", "context_dependent"):
                    fq = [qinfo[(doc, q)] for q in fut if subset == "all" or (doc, q) in cd_set]
                    if not fq:
                        continue
                    e = [tuple(q["evidence"]) in ev for q in fq]
                    dup = [_norm(q["question"]) in txt for q in fq]
                    per_doc_rows.append({
                        "run": run.name, "doc": doc, "N": n, "subset": subset, "n_future": len(fq),
                        "evidence": np.mean(e), "paragraph": np.mean([q["region"] in reg for q in fq]),
                        "answer": np.mean([any(_norm(a) in ans for a in q["answers"]) for q in fq]),
                        "duplicate": np.mean(dup), "paraphrase": np.mean([a and not b for a, b in zip(e, dup)]),
                    })

    filt = pd.concat(filt)
    n_q = len(filt)
    print(f"graded future questions: {n_q} over {filt[['run', 'doc']].drop_duplicates().shape[0]} (run, doc) pairs")
    print(f"  closed-book correct: {100 * filt.closed.mean():.1f}%   full-cache correct: {100 * filt.full.mean():.1f}%   "
          f"context-dependent: {100 * filt.context_dependent.mean():.1f}%  ({int(filt.context_dependent.sum())} questions)")
    print("  SQuAD reference: closed-book 12.7%, full 70.9%, context-dependent 59.3%\n")

    df = pd.DataFrame(per_doc_rows)
    summary = []
    print(f"{'subset':18} {'N':>3} {'docs':>5} {'questions':>9} | {'evidence':>20} | {'paraphrase':>20} | {'paragraph':>8} | {'answer':>7}")
    for (subset, n), g in df.groupby(["subset", "N"]):
        per_doc = g.groupby("doc")[["evidence", "paraphrase", "paragraph", "answer"]].mean()
        ev, lo, hi = _boot(per_doc.evidence)
        pa, plo, phi = _boot(per_doc.paraphrase)
        row = {"subset": subset, "N": int(n), "docs": len(per_doc), "questions": int(g.n_future.sum()),
               "evidence": ev, "evidence_ci": [lo, hi], "paraphrase": pa, "paraphrase_ci": [plo, phi],
               "paragraph": float(per_doc.paragraph.mean()), "answer": float(per_doc.answer.mean())}
        summary.append(row)
        print(f"{subset:18} {n:>3} {len(per_doc):>5} {row['questions']:>9} | {100 * ev:5.1f} [{100 * lo:4.1f},{100 * hi:5.1f}] | "
              f"{100 * pa:5.1f} [{100 * plo:4.1f},{100 * phi:5.1f}] | {100 * row['paragraph']:7.1f}% | {100 * row['answer']:6.1f}%")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"filter": {
            "questions": n_q, "closed_book": float(filt.closed.mean()), "full_cache": float(filt.full.mean()),
            "context_dependent": float(filt.context_dependent.mean())}, "repeat": summary}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
