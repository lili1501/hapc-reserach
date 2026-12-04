"""Question streams for the new workloads.

1. ``load_nq_documents``: read the file written by scripts/build_nq_workload.py
   with the same tuning/evaluation convention as workloads.load_documents
   (shuffle with seed 0, first 10 = tuning, the rest = evaluation).

2. ``controlled_repeat_order``: a question order with a chosen *repeat rate*:
   the share of future questions whose answer sentence was already asked about
   in the history, always by a *different* question (a paraphrase), never the
   same string (an answer cache would catch identical strings). Works on any
   document whose questions carry an ``evidence`` span (SQuAD or NQ).

   Used for the key figure: accuracy gain over KVzip vs repeat rate
   (expected: KVzip flat, HAPC rising).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict


def load_nq_documents(path: str, split: str = "eval", n_tune: int = 10, seed: int = 0,
                      max_docs: int | None = None, min_questions: int = 0) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    docs = [d for d in docs if len(d["questions"]) >= min_questions]
    docs.sort(key=lambda d: d["doc_id"])
    random.Random(seed).shuffle(docs)
    out = docs[:n_tune] if split == "tune" else docs[n_tune:]
    return out[:max_docs] if max_docs else out


def _get(q, key: str, attr: str):
    """Field access for both dict questions (NQ files) and data.Question objects."""
    return q[key] if isinstance(q, dict) else getattr(q, attr)


def evidence_key(q) -> tuple:
    """Hashable answer-sentence id. Accepts [s, e], [[s, e], ...] or a Question's list of (s, e)."""
    ev = _get(q, "evidence", "evidence")
    if ev and isinstance(ev[0], (list, tuple)):
        return tuple(tuple(x) for x in ev)
    return tuple(ev)


def question_text(q) -> str:
    return _get(q, "question", "text")


def load_nq_as_documents(path: str, split: str = "eval", n_docs: int | None = None, n_tune: int = 10,
                         seed: int = 0, min_questions: int = 0):
    """NQ workload file -> list of data.Document (same objects as the SQuAD loader).

    Questions are sorted by position in the page, so the "ordered" stream walks
    through the page (topic drift), as it does for SQuAD.
    """
    from .data import Document, Question
    out = []
    for d in load_nq_documents(path, split, n_tune, seed, n_docs, min_questions):
        qs = [Question(qid=q["qid"], text=q["question"], answers=list(q["answers"]), region=q["region"],
                       evidence=[tuple(q["evidence"])]) for q in d["questions"]]
        qs.sort(key=lambda q: (q.evidence[0][0], q.qid))
        out.append(Document(f"nq-{d['doc_id']}", d["title"], d["text"], qs, "nq",
                            n_regions=len(d.get("paragraphs", [])) or 1))
    return out


def controlled_repeat_order(questions: list[dict], n_hist: int, n_future: int,
                            repeat_rate: float, seed: int = 0):
    """Return (ordered_questions, achieved_rate) or (None, reason).

    History: n_hist questions. To make paraphrase repeats possible, history
    prefers answer sentences that have at least two questions (one is kept
    back for the future).
    Future: round(repeat_rate * n_future) questions about sentences seen in the
    history (a question not yet used), the rest about sentences never seen.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for q in questions:
        groups[evidence_key(q)].append(q)
    for g in groups.values():
        rng.shuffle(g)
    keys = list(groups)
    rng.shuffle(keys)
    multi = [k for k in keys if len(groups[k]) >= 2]
    single = [k for k in keys if len(groups[k]) == 1]

    n_rep = round(repeat_rate * n_future)
    n_new = n_future - n_rep

    # history: take one question per sentence, multi-question sentences first
    hist, hist_keys, used = [], [], set()
    for k in multi + single:
        if len(hist) >= n_hist:
            break
        hist.append(groups[k][0])
        hist_keys.append(k)
        used.add(id(groups[k][0]))
    if len(hist) < n_hist:            # fewer sentences than n_hist: allow 2nd questions
        for k in multi:
            for q in groups[k][1:-1]:
                if len(hist) >= n_hist:
                    break
                hist.append(q)
                used.add(id(q))
    if len(hist) < n_hist:
        return None, "too few questions for the history"

    seen = set(hist_keys)
    rep_pool = [q for k in hist_keys for q in groups[k] if id(q) not in used]
    rng.shuffle(rep_pool)
    new_pool = [groups[k][0] for k in keys if k not in seen]
    rng.shuffle(new_pool)
    if len(rep_pool) < n_rep:
        return None, f"only {len(rep_pool)} paraphrase repeats available, need {n_rep}"
    if len(new_pool) < n_new:
        return None, f"only {len(new_pool)} unseen sentences available, need {n_new}"

    fut = rep_pool[:n_rep] + new_pool[:n_new]
    rng.shuffle(fut)
    hist_q = {question_text(q).strip().lower() for q in hist}
    fut = [q for q in fut if question_text(q).strip().lower() not in hist_q] or fut
    achieved = sum(evidence_key(q) in seen for q in fut) / max(len(fut), 1)
    return hist + fut, achieved
