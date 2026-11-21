"""How much CAN history help on a workload? (no GPU needed)

For every future question, check whether its gold evidence sentence (or its paragraph) was already the evidence
(or paragraph) of one of the N past questions. If future questions rarely reuse what past questions needed,
no history method can gain much, whatever the signal. Uses exactly the documents and question orders of
run_experiment.py.

    python scripts/history_ceiling.py --split eval --n-docs 50 --checkpoints 20 50
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.workloads import load_documents, stream_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="squad")
ap.add_argument("--data-dir", default="data/raw")
ap.add_argument("--split", default="eval")
ap.add_argument("--n-docs", type=int, default=50)
ap.add_argument("--n-future", type=int, default=20)
ap.add_argument("--checkpoints", type=int, nargs="+", default=[20, 50])
args = ap.parse_args()

need = max(args.checkpoints) + args.n_future
docs = load_documents(args.dataset, args.data_dir, args.split, args.n_docs, min_questions=need)
print(f"{len(docs)} documents; {args.n_future} future questions each\n")
print(f"{'order':9s} {'N':>3s}  {'same sentence':>14s}  {'same paragraph':>15s}  {'overlapping words of evidence':>30s}")
for order in ("skewed", "shuffled", "ordered"):
    for n in args.checkpoints:
        same_sent = same_para = total = 0
        word_overlap = []
        for d_i, doc in enumerate(docs):
            stream = stream_for(doc, order, need, seed=d_i)
            history, future = stream[:-args.n_future][:n], stream[-args.n_future:]
            past_spans = {sp for q in history for sp in q.evidence}
            past_regions = {q.region for q in history}
            past_words = set()
            for (a, b) in past_spans:
                past_words |= set(doc.text[a:b].lower().split())
            for q in future:
                total += 1
                same_sent += any(sp in past_spans for sp in q.evidence)
                same_para += q.region in past_regions
                fw = set()
                for (a, b) in q.evidence:
                    fw |= set(doc.text[a:b].lower().split())
                if fw:
                    word_overlap.append(len(fw & past_words) / len(fw))
        wo = sum(word_overlap) / max(1, len(word_overlap))
        print(f"{order:9s} {n:3d}  {100*same_sent/total:13.1f}%  {100*same_para/total:14.1f}%  {100*wo:29.1f}%")
