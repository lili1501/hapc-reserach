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
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from transformers import DynamicCache, pipeline

import kvpress  # noqa: F401  (registers the "kv-press-text-generation" pipeline)
from kvpress import ExpectedAttentionPress, KVzipPress, SnapKVPress, StreamingLLMPress
import kvpress as _kvp

from .alloc import (headkv_budgets, AllocConfig, alloc_budgets_from_history, alloc_budgets_from_profile, budget_stats,
                    history_budget_shares)
from .attention import answer_attention, question_attention
from .data import Document, Question
from .gemma import KVzipAnyPress, compressible_layers, make_cache, text_config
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
    if q.prefix is not None:   # RULER: its own instruction + answer prefix
        return q.text
    if q.options is not None:
        opts = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(q.options))
        return f"Question: {q.text}\n{opts}\nAnswer with the number of the correct option only."
    return f"Question: {q.text}\nAnswer with a short phrase only."


def grade(q: Question, prediction: str) -> dict:
    if q.options is not None:
        choice = parse_choice(prediction, len(q.options))
        return {"correct": float(choice == q.gold)}
    if q.match_all:   # RULER multi-answer tasks: every gold string must appear
        return {"em": exact_match(prediction, q.answers), "f1": f1(prediction, q.answers),
                "correct": float(all(contains_answer(prediction, [a]) for a in q.answers))}
    return {
        "em": exact_match(prediction, q.answers),
        "f1": f1(prediction, q.answers),
        "correct": contains_answer(prediction, q.answers),
    }


# --------------------------------------------------------------------------- pipeline


# The corrected pre-tokenizer pattern transformers applies with fix_mistral_regex=True (copied from transformers 5.x).
MISTRAL_FIXED_REGEX = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
                       r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
                       r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def fix_mistral_regex(tok) -> str:
    """Same change as transformers' fix_mistral_regex=True: replace the first Split pre-tokenizer's pattern."""
    import json as _json
    import tokenizers
    js = _json.loads(tok.backend_tokenizer.to_str())
    pt = js.get("pre_tokenizer") or {}
    if pt.get("type") == "Sequence" and pt.get("pretokenizers") and pt["pretokenizers"][0].get("type") == "Split":
        old = pt["pretokenizers"][0]["pattern"].get("Regex")
        if old == MISTRAL_FIXED_REGEX:
            return "regex already correct"
        pt["pretokenizers"][0] = {"type": "Split", "pattern": {"Regex": MISTRAL_FIXED_REGEX},
                                  "behavior": "Isolated", "invert": False}
        tok._tokenizer = tokenizers.Tokenizer.from_str(_json.dumps(js))
        return "Mistral pre-tokenizer regex fixed (same pattern as transformers' fix_mistral_regex=True)"
    return f"NOT patched: unexpected pre-tokenizer {pt.get('type')!r}"


def load_pipeline(model_name: str, device: str = "cuda", dtype=torch.bfloat16, attn_impl: str = "sdpa"):
    tok = None
    if (Path(model_name) / "tekken.json").exists():   # Mistral "tekken" tokenizers (e.g. Mistral-NeMo) ship a
        from transformers import AutoTokenizer           # wrong pre-tokenizer regex; transformers asks for a fix
        tok = AutoTokenizer.from_pretrained(model_name)  # (its fix_mistral_regex flag crashes in this version)
        print("tokenizer: " + fix_mistral_regex(tok), flush=True)
    return pipeline(
        "kv-press-text-generation",
        model=model_name,
        tokenizer=tok,
        device=device,
        model_kwargs={"dtype": dtype, "attn_implementation": attn_impl},
    )


def kv_bytes_per_token(model) -> int:
    """Bytes one context token occupies in the KV cache (K and V, all layers and KV heads)."""
    cfg = text_config(model)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    itemsize = torch.finfo(model.dtype).bits // 8
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * itemsize


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def answer(pipe, context: str, questions: list[Question], press=None, max_new_tokens: int = 16) -> list[str]:
    prefixes = {q.prefix for q in questions}
    if len(prefixes) > 1:   # different answer prefixes: answer one question at a time
        return [answer(pipe, context, [q], press, max_new_tokens)[0] for q in questions]
    mnt = max([q.max_new_tokens or max_new_tokens for q in questions] or [max_new_tokens])
    kw = {"answer_prefix": next(iter(prefixes))} if None not in prefixes else {}
    out = pipe(context, questions=[format_question(q) for q in questions], press=press, max_new_tokens=mnt,
               cache=make_cache(pipe.model), **kw)
    return out["answers"]


QUERY_AGNOSTIC = {
    "streaming_llm": lambda r: StreamingLLMPress(compression_ratio=r),
    "expected_attention": lambda r: ExpectedAttentionPress(compression_ratio=r),
    "kvzip": lambda r: KVzipAnyPress(compression_ratio=r),   # = KVPress KVzipPress; also runs on Gemma-3
    "snapkv_context_end": lambda r: SnapKVPress(compression_ratio=r),  # window = end of context, no question
    # --- week-1 baselines from KVPress 0.5.5 (all compress the context before any question is seen) ---
    "adakv_expected_attention": lambda r: _kvp.AdaKVPress(press=_kvp.ExpectedAttentionPress(compression_ratio=r)),
    "criticalkv_ada": lambda r: _kvp.CriticalAdaKVPress(press=_kvp.ExpectedAttentionPress(compression_ratio=r)),
    "pyramidkv_context_end": lambda r: _kvp.PyramidKVPress(compression_ratio=r),
    "keydiff": lambda r: _kvp.KeyDiffPress(compression_ratio=r),
    "knorm": lambda r: _kvp.KnormPress(compression_ratio=r),
    "tova": lambda r: _kvp.TOVAPress(compression_ratio=r),
    "compactor": lambda r: _kvp.CompactorPress(compression_ratio=r),
    # need model-specific weights / patterns (Llama-3.1-8B, Mistral); skipped automatically otherwise
    "kvzap": lambda r: _kvp.KVzapPress(compression_ratio=r, model_type="mlp"),
    "fastkvzip": lambda r: _kvp.FastKVzipPress(compression_ratio=r),
    "duo_attention": lambda r: _kvp.DuoAttentionPress(head_compression_ratio=r),
}

# Presses that load per-model weights look them up by model.config.name_or_path. With a local model folder
# the name does not match, so we temporarily set the Hugging Face name these presses expect.
DUO_NAMES = {  # names used in KVPress's DuoAttention PATTERNS_DICT
    "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.2": "mistralai/Mistral-7B-Instruct-v0.2",
}


def press_model_name(method: str, hf_name: str | None, local_name: str) -> str:
    if not hf_name:
        return local_name
    if method == "duo_attention":
        return DUO_NAMES.get(hf_name, hf_name)
    if method == "kvzap":
        return hf_name          # -> nvidia/KVzap-mlp-<last part of the name>
    return local_name           # fastkvzip and the rest work from the local folder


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
        pipe.model.model(input_ids=context_ids, past_key_values=make_cache(pipe.model))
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
    cache = make_cache(pipe.model)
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


def answer_removed_mask(state: DocState, doc: Document, q: Question) -> Optional[np.ndarray]:
    """Context tokens to hide for the leak control: the question's gold evidence AND every occurrence of any
    gold answer string anywhere in the document (case-insensitive). None if nothing can be located."""
    if not state.token_offsets:
        return None
    spans = list(q.evidence or [])
    low = doc.text.lower()
    for a in q.answers:
        a = a.strip().lower()
        if not a:
            continue
        i = low.find(a)
        while i >= 0:
            spans.append((i, i + len(a)))
            i = low.find(a, i + 1)
    if not spans:
        return None
    n = state.context_ids.shape[1]
    m = np.zeros(n, dtype=bool)
    for a, b in spans:
        ga, gb = state.doc_start + a, state.doc_start + b
        for i, (s, e) in enumerate(state.token_offsets):
            if e > ga and s < gb:
                m[i] = True
    return m if m.any() else None


def history_scores(method: str, history_attn: list, prior: np.ndarray, lam: float = 0.9, window: int = 8,
                   n0: float = 10.0, blend: str = "linear") -> np.ndarray:
    """Scores for every history-based method after len(history_attn) requests."""
    if method in ("prior", "alloc_only"):   # alloc_only: KVzip's tokens; only the budgets use history
        return prior
    if method == "first_query":  # reuse the first request's attention (KVzip's failure case)
        return history_attn[0] if history_attn else prior
    if method == "snapkv_last_n":  # mean attention of the last N requests (professor's baseline)
        sc = HistoryScorer("window", window=window)
    elif method in ("hapc", "tokens_only"):   # tokens_only: HAPC's token scores, the base method's own budgets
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


from .probes import PROBE_SETS, SELF_PROMPT, parse_generated_questions  # noqa: E402

GENERIC_QUESTIONS = PROBE_SETS["generic"]   # kept for older code and tests

# Beyond-RAG baseline prompts (Corallo et al., 2025): zero-shot = task description; few-shot = task description +
# generic QA pairs (their Figure 2 style; generic so no test question leaks into compression).
_BR_TASK = "Answer factual questions about this document."
BEYOND_RAG_PROMPTS = {
    "beyondrag_zs": _BR_TASK,
    "beyondrag_fs": _BR_TASK + "\nExamples:\nQ: What is the capital of France?\nA: Paris.\n"
                    "Q: What is the chemical symbol for gold?\nA: Au.\nQ: In which year did World War II end?\nA: 1945.",
}


def needs_history(method: str) -> bool:
    method = split_signal(method)[0]
    return method in ("first_query", "snapkv_last_n", "hapc_no_prior", "alloc_only", "tokens_only")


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
    alloc_beta: float = 0.5,
    alloc_n0: float = 5.0,
    alloc_mode: str = "mass",
    alloc_floor: float = 0.0,
    hf_name: str | None = None,
    alloc_source: str = "history",
    head_profile: dict | None = None,
    pseudo_history: str | None = None,
    log_shares: bool = False,
    oracle_alloc: bool = False,
    diagnose: bool = False,
    leak_control: bool = False,
    head_scores: Optional[np.ndarray] = None,
    headkv_pools: tuple = (0.2, 0.5, 0.8),
    taskpress: bool = False,
    beyondrag: bool = False,
    prior_alloc: str = "global",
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

    skipped_methods, actual_compression = {}, {}
    local_name = pipe.model.config.name_or_path
    for m in agnostic_methods:
        for keep in keep_ratios:
            t = time.time()
            pipe.model.config.name_or_path = press_model_name(m, hf_name, local_name)
            try:
                press = QUERY_AGNOSTIC[m](1 - keep)
                preds = answer(pipe, format_context(doc), future, press, max_new_tokens)
                try:   # DuoAttention sets its real compression ratio itself; log it for every press
                    actual_compression.setdefault(m, {})[str(keep)] = float(press.compression_ratio)
                except Exception:
                    pass
            except Exception as e:   # e.g. no trained KVzap weights / DuoAttention pattern for this model
                skipped_methods[m] = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"  [skip] {m}: {skipped_methods[m]}", flush=True)
                break
            finally:
                pipe.model.config.name_or_path = local_name
            record(m, keep, 0, preds, time.time() - t)

    state = prepare_document(pipe, doc, prior_transform, prior)
    leak_info = None
    if leak_control:   # full cache, but the evidence and every copy of the answer are hidden from all heads
        t, n_hidden = time.time(), []
        for q in future:
            hide = answer_removed_mask(state, doc, q)
            if hide is None:
                continue
            mask = np.ones(state.prior.shape, dtype=bool)
            mask[:, :, hide] = False
            p = answer(pipe, state.context, [q], MaskPress(keep_mask=torch.from_numpy(mask)), max_new_tokens)[0]
            n_hidden.append(int(hide.sum()))
            rows.append({"doc": doc.doc_id, "source": doc.source, "method": "context_removed", "keep": 1.0,
                         "n_history": 0, "qid": q.qid, "region": q.region, "prediction": p,
                         "seconds": time.time() - t, **grade(q, p)})
        leak_info = {"n_questions": len(n_hidden), "mean_hidden_tokens": float(np.mean(n_hidden)) if n_hidden else 0.0}
    max_n = min(max(checkpoints), len(history))
    hist_attn, attn_secs = [], []
    probe_texts, probe_parsed = None, None
    if pseudo_history:   # probe questions instead of real past questions (real history is not used)
        k = max(checkpoints)
        if pseudo_history == "self":    # the model writes its own questions about the document
            gen = pipe(state.context, questions=[SELF_PROMPT.format(k=k)], press=None,
                       max_new_tokens=32 * k + 32)["answers"][0]
            probe_texts, probe_parsed = parse_generated_questions(gen, k)
        else:
            probe_texts = PROBE_SETS[pseudo_history][:k]
        for i, t in enumerate(probe_texts):
            a, sec = attention_of(pipe, state, Question(qid=f"probe{i}", text=t, answers=[], region=-1, evidence=[]),
                                  timed=True)
            hist_attn.append(a)
            attn_secs.append(sec)
    else:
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

    base_budgets = {keep: prior_budgets(state.prior_raw, keep, n_sink, prior_alloc) for keep in keep_ratios} \
        if allocation in ("prior", "hapc") else {}
    alloc_cfg = AllocConfig(beta_max=alloc_beta, n0_alloc=alloc_n0, mode=alloc_mode, sinks=n_sink, floor=alloc_floor)
    alloc_log = []
    diag = []
    hist_shares = {}
    for m in history_methods:
        for n in [c for c in checkpoints if c <= len(hist_attn)]:
            if n == 0 and needs_history(m):
                continue
            base, suf = split_signal(m)
            sc = history_scores(base, hist_by_signal[suf][:n], state.prior, lam, window, n0, blend)
            for keep in keep_ratios:
                if allocation in ("prior", "hapc"):  # per-head budgets from the prior's global ranking (KVzip-style)
                    budgets = base_budgets[keep]
                    if allocation == "hapc" and base != "tokens_only":   # HAPC-Alloc: history also moves budgets
                        if log_shares and m == "hapc" and n == max(c for c in checkpoints if c <= len(hist_attn)):
                            hist_shares[str(keep)] = history_budget_shares(
                                base_budgets[keep], hist_by_signal[suf][:n], lam, alloc_cfg).tolist()
                            kb = np.asarray(base_budgets[keep], dtype=np.float64)
                            hist_shares[f"kvzip_{keep}"] = (kb / max(kb.sum(), 1)).tolist()
                        if alloc_source == "profile":    # ablation: fixed head profile from tuning documents
                            budgets, beta = alloc_budgets_from_profile(budgets, head_profile[keep], n, alloc_cfg,
                                                                       state.prior_raw.shape[-1])
                        else:
                            budgets, beta = alloc_budgets_from_history(budgets, hist_by_signal[suf][:n], lam, alloc_cfg)
                        moved = float(abs(budgets - base_budgets[keep]).sum() / 2 / max(budgets.sum(), 1))
                        alloc_log.append({"method": m, "n_history": n, "keep": keep, "beta": beta,
                                          "moved_share": moved, "same_total": bool(budgets.sum() == base_budgets[keep].sum()),
                                          **budget_stats(budgets, base_budgets[keep], n_sink)})
                    mask = mask_with_budgets(sc, budgets, n_sink)
                    if diagnose:
                        for q in future:
                            ev = evidence_mask(state, q)
                            if ev is not None:
                                diag.append({"qid": q.qid, "method": m, "n_history": n, "keep": keep,
                                             "evidence_tokens": int(ev.sum()),
                                             "retention": float(mask[:, :, ev].mean()),
                                             "retention_any_head": float(mask[:, :, ev].any(axis=(0, 1)).mean())})
                    press = MaskPress(keep_mask=torch.from_numpy(mask))
                else:                      # same share of tokens in every head
                    press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(sc, n_sink)))
                t = time.time()
                preds = answer(pipe, state.context, future, press, max_new_tokens)
                record(m, keep, n, preds, time.time() - t)

    headkv_log = []
    if head_scores is not None:   # HeadKV baseline: budgets from retrieval-head scores, tokens from the prior (KVzip)
        if head_scores.shape != state.prior_raw.shape[:2]:
            raise ValueError(f"head scores {head_scores.shape} do not match the cache {state.prior_raw.shape[:2]}")
        n_tok = state.prior_raw.shape[-1]
        for keep in keep_ratios:
            kv_b = prior_budgets(state.prior_raw, keep, n_sink)
            for pool in headkv_pools:
                b = headkv_budgets(head_scores, int(kv_b.sum()), n_tok, pool, n_sink)
                headkv_log.append({"pool": pool, "keep": keep,
                                   "moved_share": float(abs(b - kv_b).sum() / 2 / max(b.sum(), 1)),
                                   **budget_stats(b, kv_b, n_sink)})
                press = MaskPress(keep_mask=torch.from_numpy(mask_with_budgets(state.prior, b, n_sink)))
                t = time.time()
                record(f"headkv_p{pool}", keep, 0, answer(pipe, state.context, future, press, max_new_tokens),
                       time.time() - t)
    taskpress_info = None
    if taskpress:   # TaskPress-style: one task guide's attention x value outlier size, equal budget per head
        guide = PROBE_SETS["task"][0]
        g, g_sec = attention_of(pipe, state, Question(qid="guide", text=guide, answers=[], region=-1, evidence=[]),
                                timed=True)
        vmax = np.stack([state.cache.layers[i].values[0, :, : g.shape[-1]].abs().amax(-1).float().cpu().numpy()
                         for i in compressible_layers(pipe.model)])   # (compressible layers, kv_heads, ctx)
        tp = g * (vmax / np.maximum(vmax.mean(-1, keepdims=True), 1e-12))
        taskpress_info = {"guide": guide, "guide_seconds": g_sec}
        for keep in keep_ratios:
            press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(tp, n_sink)))
            t = time.time()
            record("taskpress", keep, 0, answer(pipe, state.context, future, press, max_new_tokens), time.time() - t)

    beyondrag_info = None
    if beyondrag:   # Beyond-RAG style (Corallo et al. 2025): task prompt (+ few-shot QA) as the query, top tokens
        beyondrag_info = {}
        for name, prompt in BEYOND_RAG_PROMPTS.items():
            g, g_sec = attention_of(pipe, state, Question(qid=name, text=prompt, answers=[], region=-1, evidence=[],
                                                          prefix=""), timed=True)
            beyondrag_info[name] = g_sec
            for keep in keep_ratios:
                press = PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(protect(g, n_sink)))
                t = time.time()
                record(name, keep, 0, answer(pipe, state.context, future, press, max_new_tokens), time.time() - t)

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

    if oracle_alloc:  # oracles under KVzip's per-head budgets (the uniform-budget oracles above lose ~40 pts)
        ob = base_budgets or {keep: prior_budgets(state.prior_raw, keep, n_sink, prior_alloc) for keep in keep_ratios}
        evs = [evidence_mask(state, q) for q in future]
        own = [attention_of(pipe, state, q) for q in future]
        own = [o[0] if isinstance(o, tuple) else o for o in own]
        for keep in keep_ratios:
            for name in ("evidence_oracle_alloc", "attention_oracle_alloc"):
                preds, t = [], time.time()
                for q, ev, a in zip(future, evs, own):
                    if name == "evidence_oracle_alloc":
                        sc = state.prior + (2.0 * ev[None, None, :] if ev is not None else 0.0)
                    else:
                        sc = a
                    mask = mask_with_budgets(sc, ob[keep], n_sink)
                    if diagnose and ev is not None:
                        diag.append({"qid": q.qid, "method": name, "n_history": 0, "keep": keep,
                                     "evidence_tokens": int(ev.sum()), "retention": float(mask[:, :, ev].mean()),
                                     "retention_any_head": float(mask[:, :, ev].any(axis=(0, 1)).mean())})
                    preds += answer(pipe, state.context, [q], MaskPress(keep_mask=torch.from_numpy(mask)),
                                    max_new_tokens)
                record(name, keep, 0, preds, time.time() - t)

    meta = {
        "doc": doc.doc_id, "context_tokens": int(state.context_ids.shape[1]),
        "history_qids": [q.qid for q in history], "history_regions": [q.region for q in history],
        "future_qids": [q.qid for q in future], "prefill_seconds": state.prefill_seconds,
        "attn_seconds": attn_secs, "kv_bytes_per_token": kv_bytes_per_token(pipe.model),
        "prior": state.prior_name, "prior_seconds": state.prior_seconds, "allocation": allocation,
        "alloc": {"beta_max": alloc_beta, "n0_alloc": alloc_n0, "mode": alloc_mode, "floor": alloc_floor,
                  "log": alloc_log}
        if allocation == "hapc" else None,
        "diag": diag if diagnose else None,
        "hist_shares": hist_shares or None,
        "alloc_source": alloc_source if allocation == "hapc" else None,
        "pseudo_history": pseudo_history,
        "probe_questions": probe_texts,
        "probe_parsed": probe_parsed,
        "skipped_methods": skipped_methods or None,
        "leak_control": leak_info,
        "headkv": headkv_log or None,
        "taskpress": taskpress_info,
        "beyondrag_seconds": beyondrag_info,
        "prior_alloc": prior_alloc,
        "actual_compression": actual_compression or None,
        "answer_attn_seconds": ans_secs, "history_answer_seconds": gen_seconds, "history_answers": hist_answers,
    }
    return rows, meta


# --------------------------------------------------------------------------- proxy (no generation)


def proxy_retained(scores: np.ndarray, future_attn: list, keep: float, n_sink: int = 4) -> float:
    """Mean share of future questions' attention that lands on tokens kept by `scores`."""
    m = keep_mask(scores, keep, n_sink)
    return float(np.mean([retained_mass(m, a) for a in future_attn]))
