#!/usr/bin/env python
"""Why doesn't history help on repeated NQ questions? Reads runs made with --oracle-alloc --diagnose.

Context-dependent future questions only, split into REPEATED (answer sentence asked about in the
first N history questions) and NEW. For each keep ratio:

1. Accuracy: KVzip, HAPC (N), and two oracles that use KVzip's own per-head budgets:
   evidence_oracle_alloc (always keeps the future question's evidence tokens) and
   attention_oracle_alloc (uses the future question's own attention).
2. Evidence retention: share of (layer, head, evidence-token) entries each mask keeps
   ("retention"), and share of evidence tokens kept by at least one head ("any head").
   HAPC with N=0 is KVzip's selection (same budgets, same prior), so it stands in for KVzip.

How to read it:
  evidence oracle high (near 100%)   -> keeping the evidence is enough; the question is whether
                                        HAPC keeps it (compare retention of HAPC N vs N=0).
  evidence oracle low                -> KVzip's per-head budgets are the limit -> HAPC-Alloc.
  HAPC retention on REPEATED ~ N=0   -> the history signal does not point at the evidence.

Example:
  python scripts/nq_diag.py --runs results/d4/nq_diag/prior/nq_shuffled \
      --nq-docs $NQ_DIR/nq_docs_relaxed_q30.jsonl --history 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, paired_bootstrap, restrict  # noqa: E402

ACC_METHODS = [("kvzip", 0), ("hapc", "N"), ("evidence_oracle_alloc", 0), ("attention_oracle_alloc", 0)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--nq-docs", required=True)
    ap.add_argument("--history", type=int, default=20)
    args = ap.parse_args(argv)
    N = args.history

    ev = {}
    for line in open(args.nq_docs, encoding="utf-8"):
        d = json.loads(line)
        for q in d["questions"]:
            ev[(f"nq-{d['doc_id']}", str(q["qid"]))] = tuple(q["evidence"])

    accs, diags = [], []
    for run in args.runs:
        rows, meta = load_main(run)
        rows["qid"] = rows["qid"].astype(str)
        cd = restrict(rows, context_dependent(rows))
        lab = pd.DataFrame([{"doc": m["doc"], "qid": str(q),
                             "repeat": ev[(m["doc"], str(q))] in {ev[(m["doc"], str(h))] for h in m["history_qids"][:N]}}
                            for m in meta for q in m["future_qids"]])
        accs.append(cd.merge(lab, on=["doc", "qid"]))
        cd_pairs = set(zip(cd.doc, cd.qid))
        for m in meta:
            for r in (m.get("diag") or []):
                if (m["doc"], str(r["qid"])) in cd_pairs:
                    diags.append({**r, "doc": m["doc"], "qid": str(r["qid"])})
    A = pd.concat(accs)
    D = pd.DataFrame(diags).merge(A[["doc", "qid", "repeat"]].drop_duplicates(), on=["doc", "qid"]) if diags else None

    for keep in sorted(A.keep[A.keep > 0].unique()):
        if keep >= 1:
            continue
        print(f"\n===== keep {keep:.0%}  (context-dependent questions; repeat = asked in first {N} history) =====")
        for rep, lbl in [(True, "REPEATED"), (False, "NEW")]:
            s = A[(A.keep == keep) & (A.repeat == rep)]
            kv = s[s.method == "kvzip"].groupby("doc").correct.mean()
            line = f"{lbl:9} n={len(s[s.method == 'kvzip']):4d} | acc:"
            for meth, n in ACC_METHODS:
                nn = N if n == "N" else 0
                x = s[(s.method == meth) & (s.n_history == nn)].groupby("doc").correct.mean()
                if len(x) == 0:
                    continue
                tag = meth.replace("_oracle_alloc", "-oracle") + (f"(N={N})" if n == "N" else "")
                if meth == "kvzip":
                    line += f" {tag} {100 * x.mean():5.1f}"
                else:
                    b = paired_bootstrap(x, kv)
                    line += f" | {tag} {100 * x.mean():5.1f} ({100 * b['diff']:+.1f} [{100 * b['lo']:+.1f},{100 * b['hi']:+.1f}])"
            print(line)
            if D is not None:
                sd = D[(D.keep == keep) & (D.repeat == rep)]
                ret = " " * 25 + "| evidence kept (all heads / any head):"
                for meth, n in [("hapc", 0), ("hapc", 10), ("hapc", N), ("evidence_oracle_alloc", 0),
                                ("attention_oracle_alloc", 0)]:
                    x = sd[(sd.method == meth) & (sd.n_history == n)]
                    if len(x):
                        tag = "KVzip(=HAPC N=0)" if (meth, n) == ("hapc", 0) else \
                            (f"HAPC N={n}" if meth == "hapc" else meth.replace("_oracle_alloc", "-oracle"))
                        ret += f"  {tag} {100 * x.retention.mean():4.1f}%/{100 * x.retention_any_head.mean():4.1f}%"
                print(ret)


if __name__ == "__main__":
    main()
