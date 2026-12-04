#!/usr/bin/env python
"""Is the model answering from memory? Re-scores a main run on questions it can NOT answer from memory.

The main tables already keep only context-dependent questions (wrong closed-book, right with the full cache).
That filter can leak: a model may fail closed-book but still answer once the page reminds it of the topic.
The leak control (run with --leak-control, method context_removed) gives the model the FULL page with the
question's evidence and every copy of the answer hidden. If it still answers, the answer came from memory.

For one main run + its leak-control run (same model, dataset, documents and stream seed) this prints:
  1. leak rate     : share of context-dependent questions answered with the answer hidden.
  2. KVzip accuracy on leaked vs strict questions (strict = context-dependent AND wrong with the answer hidden).
  3. Every method vs KVzip on the STRICT questions only (95% paired bootstrap over documents).
     If the gains hold on strict questions, memory is not what drives them.

Example:
  python scripts/leak_summary.py --main results/d4/week2_llama8b_A_nq/nq_shuffled \
      --control results/d4/leak_llama8b_nq/nq_shuffled
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.analysis import context_dependent, load_main, paired_bootstrap  # noqa: E402

SKIP = {"closed_book", "full_cache", "context_removed"}


def _cd_keys(rows):
    cd = context_dependent(rows)
    cd = cd[cd.context_dependent]
    return set(zip(cd.doc.astype(str), cd.qid.astype(str)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="main run folder (e.g. .../week2_llama8b_A_nq/nq_shuffled)")
    ap.add_argument("--control", required=True, help="leak-control run folder for the same model/dataset")
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    args = ap.parse_args(argv)

    rows, _ = load_main(args.main)
    ctl, _ = load_main(args.control)
    for df in (rows, ctl):
        df["doc"], df["qid"] = df["doc"].astype(str), df["qid"].astype(str)
    cd_main, cd_ctl = _cd_keys(rows), _cd_keys(ctl)
    cr = ctl[ctl.method == "context_removed"].set_index(["doc", "qid"]).correct
    have = {k for k in cd_main if k in cr.index}
    leaked = {k for k in have if cr[k] == 1}
    strict = have - leaked

    print(f"\n=== {Path(args.main).parent.name}  vs  control {Path(args.control).parent.name} ===")
    print(f"    context-dependent questions: {len(cd_main)} (control run's own filter agrees on "
          f"{len(cd_main & cd_ctl)}); with an answer we could hide: {len(have)}")
    if not have:
        print("    no overlap: check that both runs used the same documents, --checkpoints, --n-future and seed")
        return
    print(f"    LEAK RATE: {100 * len(leaked) / len(have):.1f}% answered correctly with evidence + answer hidden "
          f"-> {len(strict)} strict questions remain")

    r = rows[[(d, q) in have for d, q in zip(rows.doc, rows.qid)]].copy()
    r["strict"] = [(d, q) in strict for d, q in zip(r.doc, r.qid)]
    line = "    KVzip acc   leaked / strict:"
    for keep in args.keeps:
        k = r[(r.method == "kvzip") & (r.keep == keep)]
        line += f"  {keep:.0%}: {100 * k[~k.strict].correct.mean():5.1f} / {100 * k[k.strict].correct.mean():5.1f}"
    print(line)

    s = r[r.strict]
    groups = s[~s.method.isin(SKIP)].groupby(["method", "n_history"])
    order = sorted(groups.groups, key=lambda k: (k[0] != "kvzip", k[1] > 0, k[0], k[1]))
    print(f"    STRICT questions ({s.doc.nunique()} documents):")
    print(f"    {'method':28} {'N':>3} | " + " | ".join(f"{k:.0%} acc (vs KVzip)".center(26) for k in args.keeps))
    for meth, n in order:
        cells = []
        for keep in args.keeps:
            kv = s[(s.method == "kvzip") & (s.keep == keep)].groupby("doc").correct.mean()
            x = s[(s.method == meth) & (s.n_history == n) & (s.keep == keep)].groupby("doc").correct.mean()
            if len(x) == 0:
                cells.append(" " * 26)
            elif meth == "kvzip":
                cells.append(f"{100 * x.mean():5.1f}".center(26))
            else:
                b = paired_bootstrap(x, kv)
                cells.append(f"{100 * x.mean():5.1f} ({100 * b['diff']:+5.1f} [{100 * b['lo']:+.1f},{100 * b['hi']:+.1f}])")
        print(f"    {meth:28} {int(n):>3} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
