"""Answer samples: what the models actually answer, for a quick look by a human reader.

For each run folder it picks random context-dependent questions (wrong without the document, right with the
full document) and lists the question, the gold answer(s) and each method's prediction, with a check mark when
it is graded correct. It also reports how many predictions are blank, per method.

    python scripts/answer_samples.py --runs results/d4/final_*_nq results/d4/final_*_squad \
        results/d4/final_*_ruler4k results/d4/final_*_ruler16k --n 6 --keep 0.2 --out results/answer_samples

Writes <out>.md (read this) and <out>.csv (every sampled row).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

COLUMNS = [("closed_book", None, "No document"), ("full_cache", None, "Full document"),
           ("kvzip", None, "KVzip"), ("hapc", 5, "KVzip + HAPC"), ("expected_attention", None, "Expected Attention")]


def context_dependent(rows: pd.DataFrame) -> set:
    cb = rows[rows.method == "closed_book"].groupby(["doc", "qid"]).correct.max()
    fc = rows[rows.method == "full_cache"].groupby(["doc", "qid"]).correct.max()
    j = pd.concat([cb.rename("cb"), fc.rename("fc")], axis=1).dropna()
    return set(j[(j.cb == 0) & (j.fc == 1)].index)


def prediction(rows, doc, qid, method, n, keep):
    x = rows[(rows.doc == doc) & (rows.qid == qid) & (rows.method == method)]
    if method not in ("closed_book", "full_cache"):
        x = x[np.isclose(x.keep, keep)]
    if n is not None:
        x = x[x.n_history == n]
    if x.empty:
        return None, None
    r = x.iloc[0]
    return ("" if pd.isna(r.prediction) else str(r.prediction)), bool(r.correct)


def sample_run(rows: pd.DataFrame, qa: dict, n: int, keep: float, seed: int = 0) -> list[dict]:
    cd = sorted(context_dependent(rows))
    rng = np.random.default_rng(seed)
    pick = [cd[i] for i in rng.choice(len(cd), size=min(n, len(cd)), replace=False)] if cd else []
    out = []
    for doc, qid in pick:
        text, answers = qa.get((doc, str(qid)), ("(question text not found)", []))
        rec = {"doc": doc, "qid": qid, "question": text, "gold": " | ".join(map(str, answers))}
        for m, h, lab in COLUMNS:
            p, c = prediction(rows, doc, qid, m, h, keep)
            rec[lab] = p
            rec[lab + " correct"] = c
        out.append(rec)
    return out


def blank_rates(rows: pd.DataFrame, keep: float) -> dict:
    res = {}
    for m, h, lab in COLUMNS:
        x = rows[rows.method == m]
        if m not in ("closed_book", "full_cache"):
            x = x[np.isclose(x.keep, keep)]
        if h is not None:
            x = x[x.n_history == h]
        if len(x):
            res[lab] = 100 * x.prediction.fillna("").astype(str).str.strip().eq("").mean()
    return res


def question_map(cfg: dict) -> dict:
    from hapc.workloads import load_documents
    need = cfg["n_future"] if cfg["dataset"] == "ruler" else max(cfg["checkpoints"]) + cfg["n_future"]
    docs = load_documents(cfg["dataset"], cfg.get("data_dir", "data/raw"), cfg["split"], cfg["n_docs"],
                          min_questions=need, stream=cfg["stream"],
                          synthetic_sentences=cfg.get("synthetic_sentences", 3000), nq_docs=cfg.get("nq_docs"),
                          ruler_len=cfg.get("ruler_len", 4096), ruler_per_task=cfg.get("ruler_per_task", 20))
    return {(d.doc_id, str(q.qid)): (q.text, list(q.answers)) for d in docs for q in d.questions}


def fmt(p, c):
    if p is None:
        return "–"
    p = p.replace("|", "/").replace("\n", " ").strip()
    return ("**[blank]**" if p == "" else p[:60]) + (" ✓" if c else " ✗")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=6, help="questions per run")
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/answer_samples")
    args = ap.parse_args()
    md = [f"# Answer samples (KV budget {int(100 * args.keep)}%)\n",
          "Random context-dependent questions: wrong without the document, right with the full document. "
          "✓ = graded correct (gold answer contained in the prediction after normalization).\n"]
    all_rows = []
    for run in args.runs:
        for cfg_path in sorted(Path(run).glob("*/config.json")):
            if not (cfg_path.parent / "rows.csv").exists():   # run still starting: no answers saved yet
                print(f"skipping {cfg_path.parent}: no rows.csv yet")
                continue
            cfg = json.loads(cfg_path.read_text())
            rows = pd.read_csv(cfg_path.parent / "rows.csv")
            recs = sample_run(rows, question_map(cfg), args.n, args.keep, args.seed)
            br = blank_rates(rows, args.keep)
            md.append(f"\n## {Path(run).name}\n")
            md.append("Blank predictions: " + ", ".join(f"{k} {v:.1f}%" for k, v in br.items()) + "\n")
            md.append("| Question | Gold | " + " | ".join(lab for _, _, lab in COLUMNS) + " |")
            md.append("|" + "---|" * (2 + len(COLUMNS)))
            for r in recs:
                q = r["question"].replace("|", "/").replace("\n", " ")
                q = q if len(q) <= 90 else q[:87] + "..."
                md.append(f"| {q} | {r['gold'][:40].replace('|', '/')} | "
                          + " | ".join(fmt(r[lab], r[lab + ' correct']) for _, _, lab in COLUMNS) + " |")
                all_rows.append({"run": Path(run).name, **r})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".md").write_text("\n".join(md) + "\n")
    pd.DataFrame(all_rows).to_csv(args.out + ".csv", index=False)
    print(f"wrote {args.out}.md and {args.out}.csv ({len(all_rows)} questions)")
