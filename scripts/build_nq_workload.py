#!/usr/bin/env python
"""Build the NQ shared-document workload (one document per Wikipedia page).

Two streaming passes over simplified-nq-train.jsonl.gz (~4 GB gzipped):
  pass 1: count usable questions per page and the length of each revision;
  pass 2: keep the canonical revision's text and the usable questions of
          qualifying pages, then place every question in the canonical text.

Example:
  python scripts/build_nq_workload.py \
      --input $NQ_DIR/simplified-nq-train.jsonl.gz \
      --out   $NQ_DIR/nq_docs.jsonl \
      --min-questions 40 --min-words 3000 --max-words 12000

Writes <out> (one JSON document per line, sorted by #questions, most first) and
<out>.stats.json (drop reasons, counts, question-per-page distribution).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hapc.nq import (CleanDoc, canonical_oldid, count_words, document_view, parse_url,  # noqa: E402
                     place_question, quick_check, usable_question)

try:
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads


def _lines(path: str, max_lines: int | None):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            if line.strip():
                yield _loads(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-questions", type=int, default=40,
                    help="usable questions a page needs (N history + 20 future fits in 40 for N=20)")
    ap.add_argument("--min-words", type=int, default=3000)
    ap.add_argument("--max-words", type=int, default=12000)
    ap.add_argument("--max-answer-words", type=int, default=8)
    ap.add_argument("--allow-tables", action="store_true", help="keep answers outside <P> paragraphs")
    ap.add_argument("--keep-multi-span", action="store_true")
    ap.add_argument("--strict-revisions", action="store_true",
                    help="place other-revision questions only by whole-paragraph match (old behaviour)")
    ap.add_argument("--max-lines", type=int, default=None, help="debug: read only the first N examples")
    args = ap.parse_args(argv)
    kw = dict(paragraph_only=not args.allow_tables, keep_multi_span=args.keep_multi_span,
              max_answer_words=args.max_answer_words)

    # ---------------- pass 1 ----------------
    t0 = time.time()
    rev_counts: dict[str, Counter] = defaultdict(Counter)   # title -> oldid -> #examples
    rev_words: dict[tuple[str, str], int] = {}
    usable_by_title: Counter = Counter()
    drops: Counter = Counter()
    n = 0
    for ex in _lines(args.input, args.max_lines):
        n += 1
        title, oldid = parse_url(ex["document_url"])
        tokens = ex["document_text"].split(" ")
        rev_counts[title][oldid] += 1
        if (title, oldid) not in rev_words:
            rev_words[(title, oldid)] = count_words(tokens)
        reason = quick_check(ex, tokens, **kw)
        if reason:
            drops[reason] += 1
        else:
            usable_by_title[title] += 1
        if n % 20000 == 0:
            print(f"[pass1] {n} examples, {len(rev_counts)} pages, {time.time() - t0:.0f}s", flush=True)

    canon = {t: canonical_oldid(c) for t, c in rev_counts.items()}
    keep_titles = {t for t, k in usable_by_title.items()
                   if k >= args.min_questions
                   and args.min_words <= rev_words[(t, canon[t])] <= args.max_words}
    print(f"[pass1] done: {n} examples, {len(rev_counts)} pages, "
          f"{len(keep_titles)} pass the filters (before revision matching)", flush=True)

    # ---------------- pass 2 ----------------
    docs: dict[str, dict] = {}
    recs: dict[str, list] = defaultdict(list)
    drops2: Counter = Counter()
    for i, ex in enumerate(_lines(args.input, args.max_lines)):
        title, oldid = parse_url(ex["document_url"])
        if title not in keep_titles:
            continue
        doc = CleanDoc(ex["document_text"])
        if oldid == canon[title] and title not in docs:
            docs[title] = document_view(ex, doc)
        rec, reason = usable_question(ex, doc, **kw)
        if rec is None:
            drops2[reason] += 1
            continue
        recs[title].append(rec)
        if (i + 1) % 20000 == 0:
            print(f"[pass2] {i + 1} examples, {time.time() - t0:.0f}s", flush=True)

    out_docs, placed, not_found, same_rev, by_sentence = [], 0, 0, 0, 0
    for title in keep_titles:
        if title not in docs:
            continue
        canon_doc = docs[title]
        qs = []
        for rec in recs[title]:
            q = place_question(rec, canon_doc, sentence_fallback=not args.strict_revisions)
            if q is None:
                not_found += 1
                continue
            q["same_revision"] = rec["oldid"] == canon[title]
            same_rev += q["same_revision"]
            by_sentence += q["placed_by"] == "sentence"
            qs.append(q)
        placed += len(qs)
        if len(qs) >= args.min_questions:
            out_docs.append({"doc_id": title, "title": title, "oldid": canon[title],
                             "n_words": canon_doc["n_words"], "text": canon_doc["text"],
                             "paragraphs": canon_doc["paragraphs"], "questions": qs})
    out_docs.sort(key=lambda d: (-len(d["questions"]), d["doc_id"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for d in out_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    qpp = sorted((len(d["questions"]) for d in out_docs), reverse=True)
    stats = {
        "examples": n, "pages": len(rev_counts), "pages_passing_pass1": len(keep_titles),
        "documents_written": len(out_docs), "questions_written": sum(qpp),
        "questions_placed": placed, "questions_same_revision": same_rev,
        "questions_placed_by_sentence_fallback": by_sentence,
        "questions_dropped_other_revision_not_found": not_found,
        "drop_reasons_pass1": dict(drops), "drop_reasons_pass2": dict(drops2),
        "questions_per_doc": {"max": qpp[0] if qpp else 0, "median": qpp[len(qpp) // 2] if qpp else 0,
                              "min": qpp[-1] if qpp else 0,
                              ">=40": sum(q >= 40 for q in qpp), ">=70": sum(q >= 70 for q in qpp),
                              ">=100": sum(q >= 100 for q in qpp)},
        "args": vars(args), "seconds": round(time.time() - t0, 1),
    }
    Path(args.out + ".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
