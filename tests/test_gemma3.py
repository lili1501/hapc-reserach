"""Gemma-3 support: only full-attention layers are scored/compressed; Llama/Mistral behaviour is unchanged.

Needs the tiny random models at /tmp/tiny (Llama) and /tmp/tiny_gemma3 (Gemma-3, 12 layers, full attention at
layers 5 and 11, attention scale != head_dim**-0.5); skipped otherwise.
"""

import os

import numpy as np
import pytest
import torch

LLAMA, GEMMA = "/tmp/tiny", "/tmp/tiny_gemma3"
need = pytest.mark.skipif(not (os.path.isdir(LLAMA) and os.path.isdir(GEMMA)), reason="tiny test models missing")

TEXT = ("The river town of Arden was founded in 1820 by Mara Quill. Its old bridge has seven arches. "
        "In 1901 a fire destroyed the mill, and the town rebuilt it in brick two years later. ") * 6


@pytest.fixture(scope="module")
def pipes():
    from hapc.runner import load_pipeline
    return {"llama": load_pipeline(LLAMA, device="cpu", dtype=torch.float32),
            "gemma": load_pipeline(GEMMA, device="cpu", dtype=torch.float32)}


def _doc():
    from hapc.data import Document, Question
    qs = [Question(qid=f"q{i}", text=t, answers=[a]) for i, (t, a) in enumerate(
        [("Who founded Arden?", "Mara Quill"), ("When was Arden founded?", "1820"),
         ("How many arches does the bridge have?", "seven"), ("What burned in 1901?", "the mill"),
         ("What was the mill rebuilt in?", "brick"), ("What is Arden?", "a river town")])]
    return Document(doc_id="d0", title="Arden", text=TEXT, questions=qs, source="test")


@need
def test_compressible_layers(pipes):
    from hapc.gemma import compressible_layers, is_hybrid
    assert compressible_layers(pipes["gemma"].model) == [5, 11] and is_hybrid(pipes["gemma"].model)
    n = pipes["llama"].model.config.num_hidden_layers
    assert compressible_layers(pipes["llama"].model) == list(range(n)) and not is_hybrid(pipes["llama"].model)


@need
def test_kvzip_any_identical_to_kvpress_on_llama(pipes):
    """Non-Gemma models take the unchanged KVzipPress path: same scores, same answers."""
    from kvpress import KVzipPress
    from hapc.gemma import KVzipAnyPress
    from hapc.runner import answer, format_context, kvzip_scores, prepare_document
    pipe, doc = pipes["llama"], _doc()
    state = prepare_document(pipe, doc, "rank", "kvzip")
    raw, _ = kvzip_scores(pipe, state.context_ids)
    np.testing.assert_array_equal(raw, state.prior_raw)
    a1 = answer(pipe, format_context(doc), doc.questions, KVzipPress(compression_ratio=0.7), 8)
    a2 = answer(pipe, format_context(doc), doc.questions, KVzipAnyPress(compression_ratio=0.7), 8)
    assert a1 == a2


@need
def test_kvzip_scores_on_gemma_full_layers_only(pipes):
    from hapc.runner import prepare_document
    pipe = pipes["gemma"]
    state = prepare_document(pipe, _doc(), "rank", "kvzip")
    T = state.context_ids.shape[1]
    assert state.prior_raw.shape == (2, 2, T)                    # 2 full-attention layers, 2 KV heads
    assert np.isfinite(state.prior_raw).all() and (state.prior_raw[..., 10:] > 0).mean() > 0.9
    assert all(layer.keys.shape[2] == T for layer in state.cache.layers)   # full cache intact, every layer


@need
def test_kvzip_scoring_crops_sliding_layers_between_chunks(pipes):
    """With chunk_size smaller than the context, every reconstruction chunk must start from the context only."""
    from transformers import DynamicCache
    from hapc.presses import KVzipCapturePress
    from hapc.runner import prepare_document
    pipe = pipes["gemma"]
    state = prepare_document(pipe, _doc(), "rank", "expected_attention")
    seen = []
    press = KVzipCapturePress(chunk_size=64)
    orig = press._perform_kvzip_compression

    def spy(model, tok):
        f = model.model.forward

        def wrapped(*a, **k):
            seen.append([layer.keys.shape[2] for layer in k["past_key_values"].layers])
            return f(*a, **k)
        model.model.forward = wrapped
        try:
            return orig(model, tok)
        finally:
            model.model.forward = f
    press._perform_kvzip_compression = spy
    with press(pipe.model):
        pipe.model.model(input_ids=state.context_ids, past_key_values=DynamicCache())
    T = state.context_ids.shape[1]
    assert len(seen) >= 2 and all(set(s) == {T} for s in seen)   # each chunk sees exactly the context
    assert press.captured.shape == (2, 2, T)


@need
def test_probe_attention_matches_eager_on_gemma(pipes):
    """Hook attention (sdpa model) equals eager attention weights on the full-attention layers."""
    from transformers import AutoModelForCausalLM, DynamicCache
    from hapc.attention import question_attention
    from hapc.runner import format_question, prepare_document
    from hapc.data import Question
    pipe = pipes["gemma"]
    state = prepare_document(pipe, _doc(), "rank", "expected_attention")
    q = Question(qid="p", text="What is this document mainly about?")
    q_ids = pipe.preprocess(state.context, [format_question(q)], answer_prefix="",
                            max_context_length=10**9)["questions_ids"][0]
    T = state.context_ids.shape[1]
    got = question_attention(pipe.model, state.cache, q_ids, T).numpy()          # (2, kv, T)
    assert got.shape == (2, 2, T)
    eager = AutoModelForCausalLM.from_pretrained(GEMMA, dtype=torch.float32, attn_implementation="eager").eval()
    cache = DynamicCache()
    with torch.no_grad():
        eager.model(input_ids=state.context_ids, past_key_values=cache)
        out = eager.model(input_ids=q_ids, past_key_values=cache, output_attentions=True,
                          position_ids=torch.arange(T, T + q_ids.shape[1]).unsqueeze(0))
    for row, li in enumerate([5, 11]):
        a = out.attentions[li][0, :, :, :T].mean(1)                                # (heads, T)
        a = a.view(2, 2, T).mean(1)
        a = a / a.sum(-1, keepdim=True)
        np.testing.assert_allclose(got[row], a.numpy(), atol=2e-5)


@need
def test_kvzip_baseline_equals_mask_with_kvzip_budgets_on_gemma(pipes):
    """KVzip run as a press == HAPC's MaskPress with KVzip scores and KVzip's global budgets (N = 0)."""
    from hapc.gemma import KVzipAnyPress
    from hapc.presses import MaskPress
    from hapc.runner import answer, prepare_document
    from hapc.scoring import mask_with_budgets, prior_budgets
    pipe, doc = pipes["gemma"], _doc()
    state = prepare_document(pipe, doc, "rank", "kvzip")
    for keep in (0.2, 0.5):
        b = prior_budgets(state.prior_raw, keep, 4)
        mask = torch.from_numpy(mask_with_budgets(state.prior_raw, b, 4))
        a_mask = answer(pipe, state.context, doc.questions, MaskPress(keep_mask=mask), 8)
        a_kvz = answer(pipe, state.context, doc.questions, KVzipAnyPress(compression_ratio=1 - keep), 8)
        assert a_mask == a_kvz


@need
def test_run_document_end_to_end_on_gemma(pipes):
    from hapc.runner import run_document
    pipe, doc = pipes["gemma"], _doc()
    heads = np.random.default_rng(0).random((2, 2))
    rows, meta = run_document(
        pipe, doc, doc.questions, n_future=3, checkpoints=(0, 2), keep_ratios=(0.2,),
        history_methods=("hapc",), agnostic_methods=("kvzip", "expected_attention", "adakv_expected_attention",
                                                     "snapkv_context_end", "compactor"),
        oracle=False, evidence_oracle=False, lam=0.95, n0=5, prior_transform="rank", prior="kvzip",
        allocation="hapc", alloc_beta=0.25, alloc_n0=5, pseudo_history="generic", log_shares=True,
        head_scores=heads, headkv_pools=(0.5,), taskpress=True, beyondrag=True, max_new_tokens=4)
    methods = {r["method"] for r in rows}
    for m in ("closed_book", "full_cache", "kvzip", "expected_attention", "adakv_expected_attention",
              "snapkv_context_end", "compactor", "hapc", "headkv_p0.5", "taskpress"):
        assert m in methods, (m, methods)
    assert not meta.get("skipped_methods"), meta.get("skipped_methods")   # nothing fell back to a skip
