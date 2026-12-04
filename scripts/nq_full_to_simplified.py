#!/usr/bin/env python
"""Convert official full-format NQ shards into the simplified format.

Why: the simplified file (v1.0-simplified/simplified-nq-train.jsonl.gz) needs a
signed-in Google account, but the full shards (v1.0/train/nq-train-XX.jsonl.gz)
are public over HTTPS. This follows Google's simplify_nq_data.py:
  document_text = " ".join(token with spaces -> "_")  over ALL document_tokens
  (HTML tokens included, so token indices in annotations stay valid), and the
  byte offsets are dropped. Output = the same fields build_nq_workload.py reads.

Example (8 shards in parallel):
  python scripts/nq_full_to_simplified.py \
      --inputs $NQ_DIR/full/nq-train-*.jsonl.gz \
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

try:
    import orjson

    def _loads(s):
        return orjson.loads(s)

    def _dumps(o):
        return orjson.dumps(o).decode()
except ImportError:  # pragma: no cover
    _loads, _dumps = json.loads, json.dumps


def _strip_bytes(span: dict) -> dict:
    return {k: v for k, v in span.items() if k not in ("start_byte", "end_byte")}


def simplify_example(ex: dict) -> dict:
    tokens = ex["document_tokens"]
    text = " ".join(t["token"].replace(" ", "_") for t in tokens)
    anns = []
    for a in ex.get("annotations", []):
        a = dict(a)
        a["long_answer"] = _strip_bytes(a.get("long_answer", {}))
        a["short_answers"] = [_strip_bytes(s) for s in a.get("short_answers", [])]
        anns.append(a)
    out = {
        "question_text": ex["question_text"],
        "example_id": ex["example_id"],
        "document_url": ex["document_url"],
        "document_text": text,
        "long_answer_candidates": [_strip_bytes(c) for c in ex.get("long_answer_candidates", [])],
        "annotations": anns,
    }
    if len(text.split(" ")) != len(tokens):
        raise ValueError(f"token count mismatch in example {ex.get('example_id')}")
    return out


def _convert_one(job):
    src, dst = job
    n = 0
    with gzip.open(src, "rt", encoding="utf-8") as fi, gzip.open(dst, "wt", encoding="utf-8") as fo:
        for line in fi:
            if line.strip():
                fo.write(_dumps(simplify_example(_loads(line))) + "\n")
                n += 1
    return src, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    files = sorted({f for pat in args.inputs for f in glob.glob(pat)})
    if not files:
        raise SystemExit("no input shards found")
    tmp_dir = args.out + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    jobs = [(f, os.path.join(tmp_dir, os.path.basename(f))) for f in files]
    total = 0
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for src, n in pool.imap_unordered(_convert_one, jobs):
            total += n
            print(f"converted {os.path.basename(src)}: {n} examples", flush=True)
    # gzip members can be concatenated byte-wise into one valid .gz file
    with open(args.out, "wb") as fo:
        for _, dst in jobs:
            with open(dst, "rb") as fi:
                shutil.copyfileobj(fi, fo)
    shutil.rmtree(tmp_dir)
    print(f"wrote {args.out}: {total} examples (expected 307,373 for the full train set)")


if __name__ == "__main__":
    main()
