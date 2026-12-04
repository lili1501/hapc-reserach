"""Shared document selection and question streams for all experiment scripts.

Documents are shuffled once with a fixed seed and split into a TUNING set (used
only to pick lambda, n0 and the blend on the proxy metric) and an EVALUATION
set (used for all reported accuracy numbers), so tuning never sees test data.
"""

from __future__ import annotations

import random
from pathlib import Path

from .data import Document, Question, download_all, load_quality, load_squad, make_stream
from .repeat_streams import controlled_repeat_order, load_nq_as_documents
from .synthetic import make_synthetic_document


RULER_QA_TASKS = ("qa_1", "qa_2")   # RULER grades these by ANY gold answer, the other 11 tasks by ALL


def load_ruler(length: int = 4096, per_task: int = 20, seed: int = 0) -> list[Document]:
    """RULER (NVIDIA; Hugging Face copy simonjegou/ruler, test split): every example is its own context with
    one question. Takes `per_task` examples from each of the 13 tasks (seeded), as one-question documents."""
    from datasets import load_dataset
    ds = load_dataset("simonjegou/ruler", str(length), split="test")
    by_task: dict[str, list[int]] = {}
    for i, t in enumerate(ds["task"]):
        by_task.setdefault(t, []).append(i)
    rng, docs = random.Random(seed), []
    for task in sorted(by_task):
        idx = sorted(rng.sample(by_task[task], min(per_task, len(by_task[task]))))
        for i in idx:
            r = ds[i]
            q = Question(qid=f"{task}_{i}", text=r["question"], answers=list(r["answer"]), region=0,
                         prefix=r["answer_prefix"], max_new_tokens=int(r["max_new_tokens"]),
                         match_all=task not in RULER_QA_TASKS)
            docs.append(Document(doc_id=f"ruler{length}_{task}_{i}", title=task, text=r["context"],
                                 questions=[q], source="ruler"))
    return docs


def load_documents(dataset: str, data_dir: str | Path = "data/raw", split: str = "eval", n_docs: int = 10,
                   n_tune: int = 10, seed: int = 0, min_questions: int = 80, stream: str = "skewed",
                   synthetic_sentences: int = 3000, nq_docs: str | Path | None = None,
                   ruler_len: int = 4096, ruler_per_task: int = 20) -> list[Document]:
    if dataset == "ruler":   # evaluation only (no tuning split is used for RULER)
        return load_ruler(ruler_len, ruler_per_task, seed)[:n_docs]
    if dataset == "synthetic":
        # synthetic documents encode the stream in how questions are generated
        cfg = {"ordered": dict(drift_at=0.5, zipf_s=1.2), "skewed": dict(drift_at=None, zipf_s=1.2),
               "shuffled": dict(drift_at=None, zipf_s=0.0)}[stream]
        base = 1000 if split == "tune" else 0
        return [make_synthetic_document(filler_sentences=synthetic_sentences, n_questions=max(min_questions, 120),
                                        seed=base + i, **cfg) for i in range(n_docs)]
    if dataset == "nq":
        # NQ pages built by scripts/build_nq_workload.py; same seed-0 shuffle and 10-doc tuning split
        if not nq_docs:
            raise ValueError("dataset nq needs nq_docs=<path to nq_docs_*.jsonl>")
        return load_nq_as_documents(str(nq_docs), split, n_docs, n_tune, seed, min_questions)
    paths = download_all(data_dir)
    if dataset == "squad":
        docs = load_squad(paths["squad_dev"], 3000, 12000) + load_squad(paths["squad_train"], 3000, 12000)
    elif dataset == "quality":
        docs = load_quality(paths["quality_dev"]) + load_quality(paths["quality_train"])
    else:
        raise ValueError(dataset)
    docs = [d for d in docs if len(d.questions) >= min_questions]
    random.Random(seed).shuffle(docs)
    pool = docs[:n_tune] if split == "tune" else docs[n_tune:]
    return pool[:n_docs]


def stream_for(doc: Document, stream: str, n: int, seed: int = 0, zipf_s: float = 1.2,
               repeat_rate: float | None = None, n_future: int | None = None):
    """Arrival order of questions. Synthetic documents already come in arrival order.

    stream="controlled": the first n - n_future questions are history; a share
    ``repeat_rate`` of the n_future future questions ask about an answer sentence
    already asked about in the history (always by a different question), the rest
    about sentences never asked. Returns None if the document cannot support the rate.
    """
    if stream == "controlled":
        if repeat_rate is None or n_future is None:
            raise ValueError("controlled stream needs repeat_rate and n_future")
        order, info = controlled_repeat_order(doc.questions, n - n_future, n_future, repeat_rate, seed)
        return order  # None if infeasible (info explains why)
    if doc.source in ("synthetic", "ruler"):
        return doc.questions[:n]
    if doc.source == "nq" and stream == "skewed":
        stream = "shuffled"  # NQ questions are real queries: shuffled order already has real popularity
    if doc.source == "quality" and stream == "skewed":
        stream = "shuffled"  # QuALITY questions have no paragraph regions
    return make_stream(doc, stream, n=n, seed=seed, zipf_s=zipf_s)
