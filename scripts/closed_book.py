"""Week-1 check 1: does the model already know the answers without the document?

For each sampled question we ask the model twice with the same prompt format:
  closed-book : no document in the prompt
  open-book   : the full document (no compression)
A question is "context-dependent" if it is wrong closed-book and right
open-book. Compression results are reported on this subset, so memorized
answers cannot hide the effect of dropping parts of the cache.

    python scripts/closed_book.py --dataset squad --n-docs 40 --n-questions 30
    python scripts/closed_book.py --dataset quality --n-docs 40
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.data import download_all, load_quality, load_squad  # noqa: E402
from hapc.runner import answer, format_context, grade, load_pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--dataset", choices=["squad", "quality"], default="squad")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--n-docs", type=int, default=40)
    ap.add_argument("--n-questions", type=int, default=30, help="per document")
    ap.add_argument("--min-words", type=int, default=3000)
    ap.add_argument("--max-words", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/closed_book")
    args = ap.parse_args()

    paths = download_all(args.data_dir)
    if args.dataset == "squad":
        docs = load_squad(paths["squad_dev"], args.min_words, args.max_words)
        docs += load_squad(paths["squad_train"], args.min_words, args.max_words)
    else:
        docs = load_quality(paths["quality_dev"]) + load_quality(paths["quality_train"])
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    docs = docs[: args.n_docs]

    pipe = load_pipeline(args.model)
    rows = []
    for d_i, doc in enumerate(docs):
        qs = rng.sample(doc.questions, min(args.n_questions, len(doc.questions)))
        closed = answer(pipe, format_context(None), qs)
        opened = answer(pipe, format_context(doc), qs)
        for q, c, o in zip(qs, closed, opened):
            gc, go = grade(q, c), grade(q, o)
            rows.append({"doc": doc.doc_id, "qid": q.qid, "question": q.text, "closed_pred": c, "open_pred": o,
                         **{f"closed_{k}": v for k, v in gc.items()}, **{f"open_{k}": v for k, v in go.items()}})
        print(f"[{d_i + 1}/{len(docs)}] {doc.title}: closed {sum(r['closed_correct'] for r in rows[-len(qs):])}/{len(qs)}")

    df = pd.DataFrame(rows)
    df["context_dependent"] = (df.closed_correct == 0) & (df.open_correct == 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.dataset}_rows.csv", index=False)
    summary = {
        "dataset": args.dataset, "model": args.model, "n_questions": len(df),
        "closed_book_accuracy": df.closed_correct.mean(), "open_book_accuracy": df.open_correct.mean(),
        "context_dependent_share": df.context_dependent.mean(),
    }
    if args.dataset == "squad":
        summary |= {"closed_book_em": df.closed_em.mean(), "open_book_em": df.open_em.mean(),
                    "closed_book_f1": df.closed_f1.mean(), "open_book_f1": df.open_f1.mean()}
    else:
        summary["chance_accuracy"] = 0.25
    (out / f"{args.dataset}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
