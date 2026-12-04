#!/usr/bin/env python
"""How many NQ pages have enough usable questions, by page length? (one pass)

For every Wikipedia page: raw question count, usable count under STRICT filters
(paragraph answers, single short answer <= 8 words, no yes/no) and under RELAXED
filters (also table/list answers, multi-span answers, answers <= 16 words), and
the word length of its canonical (most common) revision.

Prints, for each filter, a table: pages with >= K usable questions whose
canonical revision is <= W words. Counts are UPPER bounds: questions from other
revisions can still be lost when they are placed in the canonical text
(build_nq_workload.py reports that loss).

Example:
  python scripts/nq_page_stats.py --input $NQ_DIR/simplified-nq-train.jsonl.gz \
      --out results/d4/nq_page_stats.json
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

from hapc.nq import canonical_oldid, count_words, parse_url, quick_check  # noqa: E402

try:
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads

THRESHOLDS = [20, 30, 40, 50, 70, 100]
WORD_CAPS = [12000, 24000, 48000, 100000, 10 ** 9]
FILTERS = {
    "strict": dict(paragraph_only=True, keep_multi_span=False, max_answer_words=8),
    "relaxed": dict(paragraph_only=False, keep_multi_span=True, max_answer_words=16),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="results/d4/nq_page_stats.json")
    ap.add_argument("--min-words", type=int, default=3000)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--max-lines", type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    raw = Counter()
    usable = {k: Counter() for k in FILTERS}
    revs: dict[str, Counter] = defaultdict(Counter)
    words: dict[tuple, int] = {}
    opener = gzip.open if args.input.endswith(".gz") else open
    with opener(args.input, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.max_lines and i >= args.max_lines:
                break
            ex = _loads(line)
            title, oldid = parse_url(ex["document_url"])
            tokens = ex["document_text"].split(" ")
            raw[title] += 1
            revs[title][oldid] += 1
            if (title, oldid) not in words:
                words[(title, oldid)] = count_words(tokens)
            for k, kw in FILTERS.items():
                if quick_check(ex, tokens, **kw) is None:
                    usable[k][title] += 1
            if (i + 1) % 50000 == 0:
                print(f"{i + 1} examples, {time.time() - t0:.0f}s", flush=True)

    canon_words = {t: words[(t, canonical_oldid(c))] for t, c in revs.items()}
    result = {"pages": len(raw), "examples": sum(raw.values()), "min_words": args.min_words, "tables": {}}
    for k in FILTERS:
        table = {}
        for th in THRESHOLDS:
            row = {}
            for cap in WORD_CAPS:
                row[str(cap) if cap < 10 ** 9 else "any"] = sum(
                    1 for t, n in usable[k].items()
                    if n >= th and args.min_words <= canon_words[t] <= cap)
            table[str(th)] = row
        result["tables"][k] = table

    top = sorted(raw, key=lambda t: -usable["relaxed"][t])[:args.top]
    result["top_pages"] = [{"title": t, "raw": raw[t], "strict": usable["strict"][t],
                            "relaxed": usable["relaxed"][t], "words": canon_words[t],
                            "revisions": len(revs[t])} for t in top]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))

    print(f"\npages: {result['pages']}, examples: {result['examples']}, page length >= {args.min_words} words")
    caps = [str(c) if c < 10 ** 9 else "any" for c in WORD_CAPS]
    for k in FILTERS:
        print(f"\n[{k}] pages with >= K usable questions and length <= W words")
        print("   K | " + " | ".join(f"<={c:>7}" if c != "any" else f"{'any':>9}" for c in caps))
        for th in THRESHOLDS:
            print(f"{th:>4} | " + " | ".join(f"{result['tables'][k][str(th)][c]:>9}" for c in caps))
    print(f"\ntop {args.top} pages by relaxed usable questions:")
    print(f"{'raw':>5} {'strict':>6} {'relax':>6} {'words':>7} {'revs':>4}  title")
    for p in result["top_pages"]:
        print(f"{p['raw']:>5} {p['strict']:>6} {p['relaxed']:>6} {p['words']:>7} {p['revisions']:>4}  {p['title']}")
    print(f"\nwrote {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
