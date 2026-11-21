"""Plumbing tests for the model-side code on a tiny RANDOM Llama (no downloads).

These check shapes, cache handling and the attention math, not answer quality.
The attention collector is compared against the model's own eager attention.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kvpress")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, pipeline  # noqa: E402

import kvpress  # noqa: E402,F401
from hapc.attention import answer_attention, question_attention  # noqa: E402
from hapc.data import make_stream  # noqa: E402
from hapc.presses import CapturePress, PrecomputedScorePress  # noqa: E402
from hapc.runner import format_context, format_question, run_document  # noqa: E402
from hapc.synthetic import FILLER, make_synthetic_document  # noqa: E402
from kvpress import ExpectedAttentionPress  # noqa: E402
from kvpress.utils import compute_n_kept  # noqa: E402

DOC = make_synthetic_document(n_topics=3, facts_per_topic=3, filler_sentences=60, n_questions=12, seed=0)


def _tokenizer():
    pre = pre_tokenizers.Whitespace()
    words = set()
    for t in [DOC.text, format_context(DOC)] + [format_question(q) for q in DOC.questions] + FILLER:
        words |= {w for w, _ in pre.pre_tokenize_str(t)}
    vocab = {w: i for i, w in enumerate(["[UNK]", "<s>", "</s>"] + sorted(words))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", bos_token="<s>", eos_token="</s>")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    tok = _tokenizer()
    tok_dir = tmp_path_factory.mktemp("tiny_tok")
    tok.save_pretrained(tok_dir)  # KVzip reloads the tokenizer by the model's name/path
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      bos_token_id=1, eos_token_id=2)
    model = LlamaForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = 2
    model.config._name_or_path = str(tok_dir)
    pipe = pipeline("kv-press-text-generation", model=model, tokenizer=tok, device="cpu")
    return pipe


def _encode(pipe, q):
    enc = pipe.preprocess(format_context(DOC), [format_question(q)], answer_prefix="", max_context_length=10**9)
    return enc["context_ids"], enc["questions_ids"][0]


def test_question_attention_matches_eager_attention(tiny):
    model = tiny.model
    ctx, qids = _encode(tiny, DOC.questions[0])
    n = ctx.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=ctx, past_key_values=cache)
    ours = question_attention(model, cache, qids, n)
    assert ours.shape == (2, 2, n) and torch.allclose(ours.sum(-1), torch.ones(2, 2), atol=1e-5)
    assert cache.get_seq_length() == n  # question removed again

    model.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            out = model(input_ids=torch.cat([ctx, qids], 1), output_attentions=True)
    finally:
        model.config._attn_implementation = "sdpa"
    for layer, att in enumerate(out.attentions):  # (1, heads, seq, seq)
        ref = att[0, :, n:, :n].mean(1).view(2, 2, n).mean(1)
        ref = ref / ref.sum(-1, keepdim=True)
        assert torch.allclose(ours[layer], ref, atol=1e-4), f"layer {layer} mismatch"


def test_answer_attention_matches_eager_answer_tokens(tiny):
    model = tiny.model
    ctx, qids = _encode(tiny, DOC.questions[0])
    aids = qids[:, -3:].clone()  # any 3 tokens stand in for a generated answer
    n = ctx.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=ctx, past_key_values=cache)
    ours = answer_attention(model, cache, qids, aids, n, answer_only=True)
    allq = answer_attention(model, cache, qids, aids, n, answer_only=False)
    assert cache.get_seq_length() == n
    model.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            out = model(input_ids=torch.cat([ctx, qids, aids], 1), output_attentions=True)
    finally:
        model.config._attn_implementation = "sdpa"
    for layer, att in enumerate(out.attentions):
        ref = att[0, :, -3:, :n].mean(1).view(2, 2, n).mean(1)          # answer tokens only
        ref = ref / ref.sum(-1, keepdim=True)
        assert torch.allclose(ours[layer], ref, atol=1e-4), f"layer {layer} answer-only mismatch"
        ref2 = att[0, :, n:, :n].mean(1).view(2, 2, n).mean(1)          # question + answer tokens
        ref2 = ref2 / ref2.sum(-1, keepdim=True)
        assert torch.allclose(allq[layer], ref2, atol=1e-4), f"layer {layer} q+a mismatch"


def test_run_document_with_answer_signal(tiny):
    stream = make_stream(DOC, "ordered")
    rows, meta = run_document(tiny, DOC, stream, n_future=2, checkpoints=(0, 2), keep_ratios=(0.5,),
                              history_methods=("hapc", "hapc_ans", "hapc_qa"), agnostic_methods=(),
                              oracle=False, evidence_oracle=False, max_new_tokens=3)
    assert {"hapc", "hapc_ans", "hapc_qa"} <= {r["method"] for r in rows}
    assert len(meta["history_answers"]) == 2


def test_precomputed_press_keeps_top_tokens(tiny):
    model = tiny.model
    ctx, _ = _encode(tiny, DOC.questions[0])
    n = ctx.shape[1]
    full = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=ctx, past_key_values=full)
    scores = torch.rand(2, 2, n)
    press = PrecomputedScorePress(compression_ratio=0.75, scores=scores)
    comp = DynamicCache()
    with torch.no_grad(), press(model):
        model.model(input_ids=ctx, past_key_values=comp)
    k = comp.get_seq_length()
    assert k == compute_n_kept(n, 0.75)
    for layer in range(2):
        for head in range(2):
            top = scores[layer, head].topk(k).indices
            expect = full.layers[layer].keys[0, head, top]
            got = comp.layers[layer].keys[0, head]
            assert torch.allclose(expect.sort(0).values, got.sort(0).values, atol=1e-5)


def test_capture_press_records_without_compressing(tiny):
    model = tiny.model
    ctx, _ = _encode(tiny, DOC.questions[0])
    cap = CapturePress(inner=ExpectedAttentionPress(compression_ratio=0.5))
    cache = DynamicCache()
    with torch.no_grad(), cap(model):
        model.model(input_ids=ctx, past_key_values=cache)
    assert cache.get_seq_length() == ctx.shape[1]
    assert cap.stacked().shape == (2, 2, ctx.shape[1])


def test_run_document_end_to_end(tiny):
    stream = make_stream(DOC, "ordered")
    rows, meta = run_document(tiny, DOC, stream, n_future=4, checkpoints=(0, 1, 3), keep_ratios=(0.5,),
                        # KVzip keeps a different number of tokens per head via KVPress's "fake keys"
                        # patch, which needs realistic head sizes; it is checked on the real model instead.
                        agnostic_methods=("streaming_llm", "expected_attention"), max_new_tokens=3)
    methods = {r["method"] for r in rows}
    assert methods == {"closed_book", "full_cache", "streaming_llm", "expected_attention", "first_query",
                       "snapkv_last_n", "hapc", "hapc_no_prior", "hapc_no_decay", "attention_oracle",
                       "evidence_oracle"}
    assert len(meta["history_regions"]) == len(stream) - 4 and meta["context_tokens"] > 0
    assert all(r["qid"] in {q.qid for q in stream[-4:]} for r in rows)  # only future questions are graded
