"""Shared document selection and question streams for all experiment scripts.

Documents are shuffled once with a fixed seed and split into a TUNING set (used
only to pick lambda, n0 and the blend on the proxy metric) and an EVALUATION
set (used for all reported accuracy numbers), so tuning never sees test data.
"""

from __future__ import annotations

import random
from pathlib import Path

from .data import Document, Question, download_all, load_quality, load_squad, make_stream
from .synthetic import make_synthetic_document


def load_documents(dataset: str, data_dir: str | Path = "data/raw", split: str = "eval", n_docs: int = 10,
                   n_tune: int = 10, seed: int = 0, min_questions: int = 80, stream: str = "skewed",
                   synthetic_sentences: int = 3000) -> list[Document]:
    if dataset == "synthetic":
        # synthetic documents encode the stream in how questions are generated
        cfg = {"ordered": dict(drift_at=0.5, zipf_s=1.2), "skewed": dict(drift_at=None, zipf_s=1.2),
               "shuffled": dict(drift_at=None, zipf_s=0.0)}[stream]
        base = 1000 if split == "tune" else 0
        return [make_synthetic_document(filler_sentences=synthetic_sentences, n_questions=max(min_questions, 120),
                                        seed=base + i, **cfg) for i in range(n_docs)]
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


def stream_for(doc: Document, stream: str, n: int, seed: int = 0, zipf_s: float = 1.2) -> list[Question]:
    """Arrival order of questions. Synthetic documents already come in arrival order."""
    if doc.source == "synthetic":
        return doc.questions[:n]
    if doc.source == "quality" and stream == "skewed":
        stream = "shuffled"  # QuALITY questions have no paragraph regions
    return make_stream(doc, stream, n=n, seed=seed, zipf_s=zipf_s)
