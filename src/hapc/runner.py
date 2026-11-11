"""Experiment runner: prompts, baselines, and the HAPC loop for one document.

Everything goes through the KVPress text-generation pipeline so that every
method sees exactly the same prompt, tokenization and greedy decoding. The
context (shared prefix) is compressed once per (method, budget, checkpoint)
and then reused for all future questions, which is the cache-reuse setting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from transformers import DynamicCache, pipeline

import kvpress  # noqa: F401  (registers the "kv-press-text-generation" pipeline)
from kvpress import ExpectedAttentionPress, KVzipPress, SnapKVPress, StreamingLLMPress

from .attention import question_attention
from .data import Document, Question
from .metrics import contains_answer, exact_match, f1, parse_choice
from .presses import CapturePress, PrecomputedScorePress
from .scoring import HistoryScorer, keep_mask, normalize, protect

# --------------------------------------------------------------------------- prompts


def format_context(doc: Optional[Document]) -> str:
    """The shared prefix. Empty string = closed-book (no document)."""
    if doc is None:
        return ""
    return f"Read the following document and answer questions about it.\n\n{doc.text}\n\n"


def format_question(q: Question) -> str:
    if q.options is not None:
        opts = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(q.options))
        return f"Question: {q.text}\n{opts}\nAnswer with the number of the correct option only."
    return f"Question: {q.text}\nAnswer with a short phrase only."


def grade(q: Question, prediction: str) -> dict:
    if q.options is not None:
        choice = parse_choice(prediction, len(q.options))
        return {"correct": float(choice == q.gold)}
    return {
        "em": exact_match(prediction, q.answers),
        "f1": f1(prediction, q.answers),
        "correct": contains_answer(prediction, q.answers),
    }


# --------------------------------------------------------------------------- pipeline


def load_pipeline(model_name: str, device: str = "cuda", dtype=torch.bfloat16, attn_impl: str = "sdpa"):
    return pipeline(
        "kv-press-text-generation",
        model=model_name,
        device=device,
        model_kwargs={"torch_dtype": dtype, "attn_implementation": attn_impl},
    )


def answer(pipe, context: str, questions: list[Question], press=None, max_new_tokens: int = 24) -> list[str]:
    out = pipe(context, questions=[format_question(q) for q in questions], press=press, max_new_tokens=max_new_tokens)
    return out["answers"]


QUERY_AGNOSTIC = {
    "streaming_llm": lambda r: StreamingLLMPress(compression_ratio=r),
    "expected_attention": lambda r: ExpectedAttentionPress(compression_ratio=r),
    "kvzip": lambda r: KVzipPress(compression_ratio=r),
    "snapkv_context_end": lambda r: SnapKVPress(compression_ratio=r),  # window = end of context, no question
}


# --------------------------------------------------------------------------- history methods


@dataclass
class DocState:
    context: str
    context_ids: torch.Tensor
    cache: DynamicCache  # full, uncompressed context cache
    prior: np.ndarray  # (layers, kv_heads, ctx) Expected Attention prior, normalized


@torch.no_grad()
def prepare_document(pipe, doc: Document) -> DocState:
    """Prefill the context once (uncompressed) and record the Expected Attention prior."""
    context = format_context(doc)
    enc = pipe.preprocess(context, [""], answer_prefix="", max_context_length=10**9)
    context_ids = enc["context_ids"].to(pipe.model.device)
    cache = DynamicCache()
    cap = CapturePress(inner=ExpectedAttentionPress(compression_ratio=0.5))
    with cap(pipe.model):
        pipe.model.model(input_ids=context_ids, past_key_values=cache)
    raw = cap.stacked().numpy()
    prior = normalize(raw - raw.min(axis=-1, keepdims=True))  # shift to >= 0, then sum to 1 per head
    return DocState(context, context_ids, cache, prior)


@torch.no_grad()
def attention_of(pipe, state: DocState, q: Question) -> np.ndarray:
    ids = pipe.preprocess(state.context, [format_question(q)], answer_prefix="", max_context_length=10**9)[
        "questions_ids"
    ][0]
    return question_attention(pipe.model, state.cache, ids, state.context_ids.shape[1]).numpy()


def history_scores(method: str, history_attn: list[np.ndarray], prior: np.ndarray, lam: float, window: int, n0: float):
    """Scores for every history-based method after len(history_attn) requests."""
    if method == "first_query":  # reuse the first request's attention (KVzip's failure case)
        return history_attn[0] if history_attn else prior
    if method == "snapkv_last_n":  # mean attention of the last N requests (professor's baseline)
        sc = HistoryScorer("window", window=window)
    elif method == "hapc":
        sc = HistoryScorer("decay", lam=lam, prior=prior, n0=n0)
    elif method == "hapc_no_prior":
        sc = HistoryScorer("decay", lam=lam)
    elif method == "hapc_no_decay":
        sc = HistoryScorer("mean", prior=prior, n0=n0)
    else:
        raise ValueError(method)
    for a in history_attn:
        sc.update(a)
    return sc.score() if (history_attn or sc.prior is not None) else prior


def run_document(
    pipe,
    doc: Document,
    stream: list[Question],
    n_future: int = 20,
    checkpoints=(0, 5, 20, 50),
    keep_ratios=(0.1, 0.2, 0.3),
    history_methods=("first_query", "snapkv_last_n", "hapc", "hapc_no_prior", "hapc_no_decay"),
    agnostic_methods=("streaming_llm", "expected_attention", "kvzip"),
    oracle: bool = True,
    lam: float = 0.9,
    window: int = 8,
    n0: float = 10.0,
    n_sink: int = 4,
    max_new_tokens: int = 16,
) -> list[dict]:
    """All methods on one document. Returns one row per (method, keep, N, question)."""
    history, future = stream[:-n_future], stream[-n_future:]
    rows = []

    def record(method, keep, n_hist, preds, seconds):
        for q, p in zip(future, preds):
            rows.append(
                {"doc": doc.doc_id, "source": doc.source, "method": method, "keep": keep, "n_history": n_hist,
                 "qid": q.qid, "region": q.region, "prediction": p, "seconds": seconds, **grade(q, p)}
            )

    t = time.time()
    record("full_cache", 1.0, 0, answer(pipe, format_context(doc), future, None, max_new_tokens), time.time() - t)

    for m in agnostic_methods:
        for keep in keep_ratios:
            t = time.time()
            preds = answer(pipe, format_context(doc), future, QUERY_AGNOSTIC[m](1 - keep), max_new_tokens)
            record(m, keep, 0, preds, time.time() - t)

    state = prepare_document(pipe, doc)
    max_n = min(max(checkpoints), len(history))
    hist_attn = [attention_of(pipe, state, q) for q in history[:max_n]]

    for m in history_methods:
        for n in [c for c in checkpoints if c <= len(history)]:
            if n == 0 and m in ("first_query", "snapkv_last_n", "hapc_no_prior"):
                continue  # these need at least one request
            sc = history_scores(m, hist_attn[:n], state.prior, lam, window, n0)
            for keep in keep_ratios:
                press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(sc, n_sink)))
                t = time.time()
                preds = answer(pipe, state.context, future, press, max_new_tokens)
                record(m, keep, n, preds, time.time() - t)

    if oracle:  # each future question compresses with its OWN attention (not deployable)
        for keep in keep_ratios:
            preds = []
            t = time.time()
            for q in future:
                sc = protect(attention_of(pipe, state, q), n_sink)
                press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(sc))
                preds += answer(pipe, state.context, [q], press, max_new_tokens)
            record("attention_oracle", keep, 0, preds, time.time() - t)
    return rows


def retained_mass_table(future_attn: list[np.ndarray], scores: np.ndarray, keep: float, n_sink: int = 4) -> float:
    """Cheap proxy metric: mean share of future questions' attention kept by `scores`."""
    from .scoring import retained_mass

    m = keep_mask(scores, keep, n_sink)
    return float(np.mean([retained_mass(m, a) for a in future_attn]))
