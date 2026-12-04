#!/usr/bin/env python
"""Retrieval-head scores for one model (input of the HeadKV baseline).

Needle-in-a-haystack trials on the NQ TUNING pages (never the evaluation pages): a sentence
"The special magic code for <word> is <7 digits>." is inserted at several depths of 4K / 8K / 16K-token
fillers; the model is asked to repeat it, and every head's copy-hit rate is recorded while the needle is
teacher-forced (see src/hapc/heads.py). Writes <out>/<model folder>_retrieval.npy (layers x kv_heads) and a
.json summary (trials, how often the model really retrieves the needle, top heads).

    python scripts/build_retrieval_heads.py --model "$MODEL" --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl"
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.data import Document, Question  # noqa: E402
from hapc.heads import copy_scores  # noqa: E402
from hapc.repeat_streams import load_nq_as_documents  # noqa: E402
from hapc.runner import evidence_mask, load_pipeline, prepare_document  # noqa: E402

WORDS = ["harbor", "violet", "granite", "lantern", "meadow", "copper", "orchid", "falcon", "glacier", "saffron"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--nq-docs", required=True, help="NQ workload file (only its TUNING pages are used)")
    ap.add_argument("--lengths", type=int, nargs="+", default=[4000, 8000, 16000], help="filler length in tokens")
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--needles", type=int, default=4, help="different needles per (length, depth)")
    ap.add_argument("--out", default="results/heads")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pipe = load_pipeline(args.model)
    tok = pipe.tokenizer
    pages = load_nq_as_documents(args.nq_docs, "tune", 10, 10, 0, 0)
    hay_ids = tok("\n\n".join(p.text for p in pages), add_special_tokens=False)["input_ids"]
    print(f"haystack: {len(pages)} NQ tuning pages, {len(hay_ids)} tokens", flush=True)
    rng = random.Random(args.seed)
    scores, retrieved, n_trials, n_skipped = [], 0, 0, 0
    t0 = time.time()
    for L in args.lengths:
        if L > len(hay_ids):
            print(f"  skip length {L}: haystack has only {len(hay_ids)} tokens", flush=True)
            continue
        start = rng.randrange(0, len(hay_ids) - L)
        filler = tok.decode(hay_ids[start:start + L])
        for depth in args.depths:
            for k in range(args.needles):
                word, code = rng.choice(WORDS), str(rng.randrange(10**6, 10**7))
                needle = f"The special magic code for {word} is {code}."
                cut = filler.find(". ", int(depth * len(filler)))
                cut = len(filler) if cut < 0 else cut + 2
                text = filler[:cut] + needle + " " + filler[cut:]
                doc = Document(doc_id=f"needle_{L}_{depth}_{k}", title="needle", text=text, questions=[], source="needle")
                state = prepare_document(pipe, doc)
                q = Question(qid="n", text="", answers=[code], evidence=[(cut, cut + len(needle))])
                mask = evidence_mask(state, q)
                if mask is None:
                    n_skipped += 1
                    continue
                question = (f"What is the special magic code for {word} mentioned in the document? "
                            "Repeat the exact sentence that states it.")
                q_ids = pipe.preprocess(state.context, [question], answer_prefix="", max_context_length=10**9)[
                    "questions_ids"][0]
                a_ids = tok(needle, add_special_tokens=False, return_tensors="pt")["input_ids"]
                scores.append(copy_scores(pipe.model, state.cache, q_ids, a_ids, state.context_ids, mask))
                out = pipe(state.context, questions=[question], max_new_tokens=32)["answers"][0]
                retrieved += int(code in out)
                n_trials += 1
        print(f"  length {L}: {n_trials} trials so far, model retrieved the code in {retrieved}", flush=True)
    if not scores:
        raise SystemExit("no trials could be scored (tokenizer offsets unavailable?)")
    s = np.mean(scores, axis=0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(args.model.rstrip("/")).name
    np.save(out_dir / f"{name}_retrieval.npy", s)
    top = np.dstack(np.unravel_index(np.argsort(-s, axis=None)[:10], s.shape))[0]
    summary = {"model": args.model, "shape": list(s.shape), "trials": n_trials, "skipped": n_skipped,
               "needle_retrieval_rate": retrieved / n_trials, "mean_score": float(s.mean()),
               "share_heads_above_0.1": float((s > 0.1).mean()),
               "top10_layer_head_score": [[int(l), int(h), float(s[l, h])] for l, h in top],
               "lengths": args.lengths, "depths": args.depths, "needles": args.needles,
               "seconds": time.time() - t0}
    (out_dir / f"{name}_retrieval.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
