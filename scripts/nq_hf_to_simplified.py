#!/usr/bin/env python
"""Convert Google's Hugging Face copy of NQ (Parquet) to the simplified format.

Source: huggingface.co/datasets/google-research-datasets/natural_questions,
config "default", files default/train-*.parquet (307,373 examples, ~57 GB).
The Google Cloud bucket now refuses anonymous downloads, so this is the
route that works from HiPerGator.

Output fields are exactly what build_nq_workload.py reads (same as Google's
simplified file): example_id, document_url, question_text, document_text
(ALL tokens incl. HTML tags joined by spaces, spaces inside tokens -> "_",
so annotation token indices stay valid), long_answer_candidates, annotations.

Hugging Face stores "sequence of dict" features as a dict of lists; plain
Parquet readers may also return a list of dicts. Both layouts are handled.

Example:
  python scripts/nq_hf_to_simplified.py \
      --inputs "$NQ_DIR/hf/default/train-*.parquet" \
      --out    $NQ_DIR/simplified-nq-train.jsonl.gz --workers 8
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import multiprocessing as mp

COLUMNS = ["id", "document", "question", "long_answer_candidates", "annotations"]
YES_NO = {0: "NO", 1: "YES"}


def _rows(x) -> list[dict]:
    """dict of lists -> list of dicts (or pass a list of dicts through)."""
    if x is None:
        return []
    if isinstance(x, dict):
        keys = list(x)
        n = len(x[keys[0]]) if keys else 0
        return [{k: x[k][i] for k in keys} for i in range(n)]
    return list(x)


def _tokens(doc_tokens) -> list[str]:
    if isinstance(doc_tokens, dict):
        return list(doc_tokens["token"])
    return [t["token"] for t in doc_tokens]


def _span(d: dict) -> dict:
    return {"start_token": int(d["start_token"]), "end_token": int(d["end_token"])}


def convert_row(row: dict) -> dict:
    doc = row["document"]
    toks = _tokens(doc["tokens"])
    text = " ".join(t.replace(" ", "_") for t in toks)
    q = row["question"]
    cands = [{**_span(c), "top_level": bool(c["top_level"])} for c in _rows(row["long_answer_candidates"])]
    anns = []
    for a in _rows(row["annotations"]):
        la = a["long_answer"]
        if isinstance(la, list):          # defensive: some readers wrap structs
            la = la[0] if la else {"start_token": -1, "end_token": -1, "candidate_index": -1}
        yn = a.get("yes_no_answer", -1)
        anns.append({
            "yes_no_answer": YES_NO.get(int(yn) if yn is not None else -1, "NONE"),
            "long_answer": {**_span(la), "candidate_index": int(la["candidate_index"])},
            "short_answers": [_span(s) for s in _rows(a["short_answers"])],
        })
    out = {
        "example_id": str(row["id"]),
        "document_url": doc["url"],
        "document_title": doc.get("title", ""),
        "question_text": q["text"] if isinstance(q, dict) else str(q),
        "document_text": text,
        "long_answer_candidates": cands,
        "annotations": anns,
    }
    if len(text.split(" ")) != len(toks):
        raise ValueError(f"token count mismatch in example {row['id']}")
    return out


def _convert_file(job):
    import pyarrow.parquet as pq
    src, dst, batch_size = job
    pf = pq.ParquetFile(src)
    cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
    n = 0
    with gzip.open(dst, "wt", encoding="utf-8") as fo:
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            for row in batch.to_pylist():
                fo.write(json.dumps(convert_row(row), ensure_ascii=False) + "\n")
                n += 1
    return src, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    files = sorted({f for pat in args.inputs for f in glob.glob(pat)})
    if not files:
        raise SystemExit("no parquet files found")
    tmp_dir = args.out + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    jobs = [(f, os.path.join(tmp_dir, os.path.basename(f) + ".jsonl.gz"), args.batch_size) for f in files]
    total = 0
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for src, n in pool.imap_unordered(_convert_file, jobs):
            total += n
            print(f"converted {os.path.basename(src)}: {n} examples (total {total})", flush=True)
    with open(args.out, "wb") as fo:           # gzip members concatenate into one valid file
        for _, dst, _ in jobs:
            with open(dst, "rb") as fi:
                shutil.copyfileobj(fi, fo)
    shutil.rmtree(tmp_dir)
    print(f"wrote {args.out}: {total} examples (expected 307,373 for the full train split)")


if __name__ == "__main__":
    main()
