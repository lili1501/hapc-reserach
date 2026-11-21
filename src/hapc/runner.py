"""Experiment runner: prompts, baselines, and the HAPC loop for one document.

Everything goes through the KVPress text-generation pipeline so that every
method sees exactly the same prompt, tokenization and greedy decoding. The
context (shared prefix) is compressed once per (method, budget, checkpoint)
and then reused for all future questions, which is the cache-reuse setting.

History attention is collected while the full (uncompressed) cache is still
in memory: the first N questions are served from the full cache (a warm-up
phase), then the cache is compressed. The cost of that collection is timed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from transformers import DynamicCache, pipeline

import kvpress  # noqa: F401  (registers the "kv-press-text-generation" pipeline)
from kvpress import ExpectedAttentionPress, KVzipPress, SnapKVPress, StreamingLLMPress

from .attention import answer_attention, question_attention
from .data import Document, Question
from .metrics import contains_answer, exact_match, f1, parse_choice
from .presses import CapturePress, KVzipCapturePress, MaskPress, PrecomputedScorePress
from .scoring import (HistoryScorer, keep_mask, mask_with_budgets, prior_budgets, protect, retained_mass,
                      transform_prior)

CONTEXT_HEADER = "Read the following document and answer questions about it.\n\n"

# --------------------------------------------------------------------------- prompts


def format_context(doc: Optional[Document]) -> str:
    """The shared prefix. Empty string = closed-book (no document)."""
    if doc is None:
        return ""
    return f"{CONTEXT_HEADER}{doc.text}\n\n"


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
        model_kwargs={"dtype": dtype, "attn_implementation": attn_impl},
    )


def kv_bytes_per_token(model) -> int:
    """Bytes one context token occupies in the KV cache (K and V, all layers and KV heads)."""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    itemsize = torch.finfo(model.dtype).bits // 8
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * itemsize


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def answer(pipe, context: str, questions: list[Question], press=None, max_new_tokens: int = 16) -> list[str]:
    out = pipe(context, questions=[format_question(q) for q in questions], press=press, max_new_tokens=max_new_tokens)
    return out["answers"]


QUERY_AGNOSTIC = {
    "streaming_llm": lambda r: StreamingLLMPress(compression_ratio=r),
    "expected_attention": lambda r: ExpectedAttentionPress(compression_ratio=r),
    "kvzip": lambda r: KVzipPress(compression_ratio=r),
    "snapkv_context_end": lambda r: SnapKVPress(compression_ratio=r),  # window = end of context, no question
}

HISTORY_METHODS = ("first_query", "snapkv_last_n", "hapc", "hapc_no_prior", "hapc_no_decay")

# --------------------------------------------------------------------------- per-document state


@dataclass
class DocState:
    context: str
    context_ids: torch.Tensor
    cache: DynamicCache  # full, uncompressed context cache
    prior_raw: np.ndarray  # (layers, kv_heads, ctx) raw prior scores (Expected Attention or KVzip)
    prior: np.ndarray  # transformed prior (sums to 1 per row)
    token_offsets: list = field(default_factory=list)  # char span of each context token in the templated string
    doc_start: int = 0  # char index of Document.text inside the templated string
    prefill_seconds: float = 0.0
    prior_name: str = "expected_attention"
    prior_seconds: float = 0.0  # extra time to compute the prior (KVzip only)


def _templated_context(pipe, context: str) -> str:
    """The exact string KVPress tokenizes for the context (mirrors pipeline.preprocess)."""
    tok = pipe.tokenizer
    if tok.chat_template is None:
        return (getattr(tok, "bos_token", "") or "") + context
    sep = "#" * (len(context) + 10)
    full = tok.apply_chat_template([{"role": "user", "content": context + sep}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)
    return full.split(sep)[0]


PRIORS = ("expected_attention", "kvzip")


@torch.no_grad()
def kvzip_scores(pipe, context_ids) -> tuple[np.ndarray, float]:
    """KVzip's query-agnostic scores (layers, kv_heads, context_len) from a separate, throw-away prefill."""
    press = KVzipCapturePress()
    _sync()
    t0 = time.perf_counter()
    with press(pipe.model):
        pipe.model.model(input_ids=context_ids, past_key_values=DynamicCache())
    _sync()
    if press.captured is None:
        raise RuntimeError("KVzip did not produce scores")
    return press.captured.numpy(), time.perf_counter() - t0


@torch.no_grad()
def prepare_document(pipe, doc: Document, prior_transform: str = "shift", prior: str = "expected_attention") -> DocState:
    """Prefill the context once (uncompressed) and record the prior (Expected Attention by default, or KVzip)."""
    if prior not in PRIORS:
        raise ValueError(f"unknown prior {prior!r}; choose from {PRIORS}")
    context = format_context(doc)
    enc = pipe.preprocess(context, [""], answer_prefix="", max_context_length=10**9)
    context_ids = enc["context_ids"].to(pipe.model.device)
    cache = DynamicCache()
    cap = CapturePress(inner=ExpectedAttentionPress(compression_ratio=0.5))
    _sync()
    t0 = time.perf_counter()
    with cap(pipe.model):
        pipe.model.model(input_ids=context_ids, past_key_values=cache)
    _sync()
    prefill = time.perf_counter() - t0
    raw = cap.stacked().numpy()
    prior_seconds = 0.0
    if prior == "kvzip":
        raw, prior_seconds = kvzip_scores(pipe, context_ids)
        if raw.shape != cap.stacked().shape:
            raise RuntimeError(f"KVzip scores {raw.shape} do not match the cache {tuple(cap.stacked().shape)}")

    templated = _templated_context(pipe, context)
    offsets, doc_start = [], 0
    try:
        o = pipe.tokenizer(templated, add_special_tokens=False, return_offsets_mapping=True)
        if o["input_ids"] == context_ids[0].tolist():
            offsets = o["offset_mapping"]
            doc_start = templated.find(context) + len(CONTEXT_HEADER)
    except (NotImplementedError, ValueError):
        pass  # slow tokenizers have no offsets; the evidence oracle is then skipped
    return DocState(context, context_ids, cache, raw, transform_prior(raw, prior_transform), offsets, doc_start,
                    prefill, prior, prior_seconds)


@torch.no_grad()
def attention_of(pipe, state: DocState, q: Question, timed: bool = False):
    ids = pipe.preprocess(state.context, [format_question(q)], answer_prefix="", max_context_length=10**9)[
        "questions_ids"
    ][0]
    _sync()
    t0 = time.perf_counter()
    a = question_attention(pipe.model, state.cache, ids, state.context_ids.shape[1]).numpy()
    _sync()
    return (a, time.perf_counter() - t0) if timed else a


def answer_attention_of(pipe, state: DocState, q: Question, answer_text: str, answer_only: bool = True,
                        timed: bool = False):
    """Attention of the model's own answer to a past question (falls back to the question if the answer is empty)."""
    ans_ids = pipe.tokenizer(answer_text.strip(), add_special_tokens=False, return_tensors="pt")["input_ids"]
    if ans_ids.shape[1] == 0:
        return attention_of(pipe, state, q, timed)
    q_ids = pipe.preprocess(state.context, [format_question(q)], answer_prefix="", max_context_length=10**9)[
        "questions_ids"
    ][0]
    _sync()
    t0 = time.perf_counter()
    a = answer_attention(pipe.model, state.cache, q_ids, ans_ids, state.context_ids.shape[1], answer_only).numpy()
    _sync()
    return (a, time.perf_counter() - t0) if timed else a


# history methods that use the attention of past ANSWERS instead of past questions: <method>_ans / <method>_qa
SIGNAL_SUFFIXES = {"_ans": "answer", "_qa": "question+answer"}


def split_signal(method: str) -> tuple[str, str]:
    for suf in SIGNAL_SUFFIXES:
        if method.endswith(suf):
            return method[: -len(suf)], suf
    return method, ""


def evidence_mask(state: DocState, q: Question) -> Optional[np.ndarray]:
    """Boolean mask over context tokens that overlap the question's gold evidence (None if unknown)."""
    if not q.evidence or not state.token_offsets:
        return None
    n = state.context_ids.shape[1]
    m = np.zeros(n, dtype=bool)
    for a, b in q.evidence:
        ga, gb = state.doc_start + a, state.doc_start + b
        for i, (s, e) in enumerate(state.token_offsets):
            if e > ga and s < gb:
                m[i] = True
    return m if m.any() else None


def history_scores(method: str, history_attn: list, prior: np.ndarray, lam: float = 0.9, window: int = 8,
                   n0: float = 10.0, blend: str = "linear") -> np.ndarray:
    """Scores for every history-based method after len(history_attn) requests."""
    if method == "prior":
        return prior
    if method == "first_query":  # reuse the first request's attention (KVzip's failure case)
        return history_attn[0] if history_attn else prior
    if method == "snapkv_last_n":  # mean attention of the last N requests (professor's baseline)
        sc = HistoryScorer("window", window=window)
    elif method == "hapc":
        sc = HistoryScorer("decay", lam=lam, prior=prior, n0=n0, blend=blend)
    elif method == "hapc_no_prior":
        sc = HistoryScorer("decay", lam=lam)
    elif method == "hapc_no_decay":
        sc = HistoryScorer("mean", prior=prior, n0=n0, blend=blend)
    else:
        raise ValueError(method)
    for a in history_attn:
        sc.update(a)
    return sc.score() if (history_attn or sc.prior is not None) else prior


def needs_history(method: str) -> bool:
    method = split_signal(method)[0]
    return method in ("first_query", "snapkv_last_n", "hapc_no_prior")


# --------------------------------------------------------------------------- main loop


def run_document(
    pipe,
    doc: Document,
    stream: list[Question],
    n_future: int = 20,
    checkpoints=(0, 5, 20, 50),
    keep_ratios=(0.1, 0.2, 0.3),
    history_methods=HISTORY_METHODS,
    agnostic_methods=("streaming_llm", "expected_attention", "kvzip"),
    oracle: bool = True,
    evidence_oracle: bool = True,
    closed_book: bool = True,
    lam: float = 0.9,
    window: int = 8,
    n0: float = 10.0,
    blend: str = "linear",
    prior_transform: str = "shift",
    n_sink: int = 4,
    max_new_tokens: int = 16,
    prior: str = "expected_attention",
    allocation: str = "uniform",
) -> tuple[list[dict], dict]:
    """All methods on one document.

    Returns (rows, meta): one row per (method, keep, N, future question), and
    per-document metadata (history regions for the popularity analysis,
    prefill and attention-collection timings, context length).
    """
    history, future = stream[:-n_future], stream[-n_future:]
    rows = []

    def record(method, keep, n_hist, preds, seconds):
        for q, p in zip(future, preds):
            rows.append(
                {"doc": doc.doc_id, "source": doc.source, "method": method, "keep": keep, "n_history": n_hist,
                 "qid": q.qid, "region": q.region, "prediction": p, "seconds": seconds, **grade(q, p)}
            )

    if closed_book:
        t = time.time()
        record("closed_book", 0.0, 0, answer(pipe, format_context(None), future, None, max_new_tokens), time.time() - t)
    t = time.time()
    record("full_cache", 1.0, 0, answer(pipe, format_context(doc), future, None, max_new_tokens), time.time() - t)

    for m in agnostic_methods:
        for keep in keep_ratios:
            t = time.time()
            preds = answer(pipe, format_context(doc), future, QUERY_AGNOSTIC[m](1 - keep), max_new_tokens)
            record(m, keep, 0, preds, time.time() - t)

    state = prepare_document(pipe, doc, prior_transform, prior)
    max_n = min(max(checkpoints), len(history))
    hist_attn, attn_secs = [], []
    for q in history[:max_n]:
        a, sec = attention_of(pipe, state, q, timed=True)
        hist_attn.append(a)
        attn_secs.append(sec)
    signals = {""}
    signals |= {split_signal(m)[1] for m in history_methods}
    hist_by_signal = {"": hist_attn}
    ans_secs, gen_seconds, hist_answers = [], 0.0, []
    if signals & set(SIGNAL_SUFFIXES):   # answer the past questions with the full cache, then record answer attention
        t = time.time()
        hist_answers = answer(pipe, state.context, history[:max_n], None, max_new_tokens) if max_n else []
        gen_seconds = time.time() - t
        for suf in signals & set(SIGNAL_SUFFIXES):
            lst = []
            for q, ans in zip(history[:max_n], hist_answers):
                a, sec = answer_attention_of(pipe, state, q, ans, answer_only=(suf == "_ans"), timed=True)
                lst.append(a)
                ans_secs.append(sec)
            hist_by_signal[suf] = lst

    for m in history_methods:
        for n in [c for c in checkpoints if c <= len(history)]:
            if n == 0 and needs_history(m):
                continue
            base, suf = split_signal(m)
            sc = history_scores(base, hist_by_signal[suf][:n], state.prior, lam, window, n0, blend)
            for keep in keep_ratios:
                if allocation == "prior":  # per-head budgets from the prior's global ranking (KVzip-style)
                    mask = mask_with_budgets(sc, prior_budgets(state.prior_raw, keep, n_sink), n_sink)
                    press = MaskPress(keep_mask=torch.from_numpy(mask))
                else:                      # same share of tokens in every head
                    press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(sc, n_sink)))
                t = time.time()
                preds = answer(pipe, state.context, future, press, max_new_tokens)
                record(m, keep, n, preds, time.time() - t)

    if oracle:  # each future question compresses with its OWN attention (not deployable)
        own = [attention_of(pipe, state, q) for q in future]
        for keep in keep_ratios:
            preds, t = [], time.time()
            for q, a in zip(future, own):
                press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(a, n_sink)))
                preds += answer(pipe, state.context, [q], press, max_new_tokens)
            record("attention_oracle", keep, 0, preds, time.time() - t)

    if evidence_oracle and all(evidence_mask(state, q) is not None for q in future):
        for keep in keep_ratios:  # always keep the gold-evidence tokens, fill the rest by the prior
            preds, t = [], time.time()
            for q in future:
                ev = evidence_mask(state, q)
                sc = state.prior + 2.0 * ev[None, None, :]
                press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(sc, n_sink)))
                preds += answer(pipe, state.context, [q], press, max_new_tokens)
            record("evidence_oracle", keep, 0, preds, time.time() - t)

    meta = {
        "doc": doc.doc_id, "context_tokens": int(state.context_ids.shape[1]),
        "history_qids": [q.qid for q in history], "history_regions": [q.region for q in history],
        "future_qids": [q.qid for q in future], "prefill_seconds": state.prefill_seconds,
        "attn_seconds": attn_secs, "kv_bytes_per_token": kv_bytes_per_token(pipe.model),
        "prior": state.prior_name, "prior_seconds": state.prior_seconds, "allocation": allocation,
        "answer_attn_seconds": ans_secs, "history_answer_seconds": gen_seconds, "history_answers": hist_answers,
    }
    return rows, meta


# --------------------------------------------------------------------------- proxy (no generation)


def proxy_retained(scores: np.ndarray, future_attn: list, keep: float, n_sink: int = 4) -> float:
    """Mean share of future questions' attention that lands on tokens kept by `scores`."""
    m = keep_mask(scores, keep, n_sink)
    return float(np.mean([retained_mass(m, a) for a in future_attn]))
