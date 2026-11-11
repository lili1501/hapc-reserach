"""HAPC demo interface (Gradio). PLACEHOLDER for the Week-4 interface.

Current state: the layout, controls and visualizations are real, but the
"attention" of past questions is MOCKED with word overlap between a question
and each sentence, and no language model is called. The real backend
(hapc.runner on HiPerGator) will replace `mock_backend` in Week 4.

    pip install gradio
    python ui/app.py            # opens http://127.0.0.1:7860
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hapc.data import load_quality, load_squad, make_stream  # noqa: E402
from hapc.scoring import HistoryScorer, keep_mask, normalize  # noqa: E402

# Llama-3.2-3B KV cache size per token in bf16: 2 (K and V) x 28 layers x 8 KV heads x 128 dims x 2 bytes
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2
TOKENS_PER_WORD = 1.3  # rough English estimate; the real backend counts tokens exactly

METHODS = ["Full cache (no compression)", "Query-agnostic prior", "SnapKV-last-N", "HAPC (decay + prior)"]


def load_docs() -> dict:
    sample = ROOT / "data" / "sample"
    docs = load_squad(sample / "squad_sample.json") + load_quality(sample / "quality_sample.jsonl")
    return {f"{d.title} ({d.source}, {len(d.questions)} questions)": d for d in docs}


DOCS = load_docs()


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}


def mock_attention(question: str, sents: list[str]) -> np.ndarray:
    """MOCK: word overlap stands in for real question->document attention."""
    q = _words(question)
    return normalize(np.array([len(q & _words(s)) + 0.05 for s in sents]))


def mock_backend(doc_key: str, method: str, keep_pct: float, n_past: int, question: str):
    doc = DOCS[doc_key]
    sents = sentences(doc.text)
    keep = keep_pct / 100
    prior = normalize(np.array([len(s.split()) for s in sents], float))  # MOCK prior: longer sentences
    past = make_stream(doc, "shuffled", seed=0)[: int(n_past)]

    if method.startswith("Full"):
        score, keep = np.ones(len(sents)), 1.0
    elif method.startswith("Query-agnostic"):
        score = prior
    else:
        sc = (HistoryScorer("window", window=8) if method.startswith("SnapKV")
              else HistoryScorer("decay", lam=0.9, prior=prior, n0=10))
        for q in past:
            sc.update(mock_attention(q.text, sents))
        score = sc.score() if sc.n or sc.prior is not None else prior
    mask = keep_mask(score, keep, n_sink=1)

    spans = "".join(
        f'<span style="background:{"#CFE8D4" if m else "transparent"};color:{"#16351f" if m else "#8a909c"}">'
        f"{html.escape(s)}</span> "
        for s, m in zip(sents, mask)
    )
    highlighted = (
        '<div style="max-height:360px;overflow-y:auto;border:1px solid #d0d4da;border-radius:8px;'
        f'padding:10px 12px;line-height:1.55;font-size:14px">{spans}</div>'
        '<div style="font-size:12px;color:#666;margin-top:4px">'
        '<span style="background:#CFE8D4;padding:0 6px">kept</span> &nbsp; grey text = dropped</div>'
    )
    n_tok = int(len(doc.text.split()) * TOKENS_PER_WORD)
    full_mb = n_tok * KV_BYTES_PER_TOKEN / 1e6
    comp_mb = full_mb * keep
    stats = (f"**KV memory for this document (Llama-3.2-3B, bf16, estimated):** "
             f"{full_mb:,.0f} MB full -> {comp_mb:,.0f} MB kept ({100 * (1 - keep):.0f}% saved)\n\n"
             f"**Past questions used:** {len(past)}  |  **Sentences kept:** {int(mask.sum())}/{len(sents)}")
    if question.strip():
        q_att = mock_attention(question, sents)
        stats += f"\n\n**Share of your question's (mock) attention on kept text:** {100 * float((q_att * mask).sum()):.0f}%"

    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.bar(range(len(sents)), score, color=["#3C8D4F" if m else "#C9CED6" for m in mask], width=1.0)
    ax.set_xlabel("sentence position in document")
    ax.set_ylabel("score")
    ax.set_title("Importance score per sentence (green = kept)")
    fig.tight_layout()

    answer = "(placeholder) The model's answer from the compressed cache will appear here."
    full_answer = "(placeholder) The full-cache answer will appear here for comparison."
    past_list = "**Recent past questions (replayed from the dataset)**\n\n" + (
        "\n".join(f"- {q.text}" for q in past[-10:]) or "(none yet: cold start uses the prior only)")
    return answer, full_answer, stats, highlighted, fig, past_list


def build_demo():
    import gradio as gr

    with gr.Blocks(title="HAPC: history-aware KV cache compression") as demo:
        gr.Markdown("## HAPC demo: keep the parts of a shared document that past questions used\n"
                    "*Placeholder: attention is mocked with word overlap and no model is called yet.*")
        with gr.Row():
            with gr.Column(scale=1):
                doc = gr.Dropdown(list(DOCS), value=list(DOCS)[0], label="Shared document")
                method = gr.Radio(METHODS, value=METHODS[-1], label="Compression method")
                keep = gr.Slider(10, 100, value=20, step=5, label="Memory budget (% of KV cache kept)")
                n_past = gr.Slider(0, 100, value=20, step=1, label="Past questions seen (N)")
                question = gr.Textbox(label="Your question", placeholder="Ask about the document...")
                run = gr.Button("Answer", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    ans = gr.Textbox(label="Answer (compressed cache)")
                    full = gr.Textbox(label="Answer (full cache)")
                stats = gr.Markdown()
                plot = gr.Plot(label="Scores")
                gr.Markdown("**What the compressed cache keeps**")
                text = gr.HTML()
                past = gr.Markdown(label="Recent past questions")
        inputs = [doc, method, keep, n_past, question]
        outputs = [ans, full, stats, text, plot, past]
        run.click(mock_backend, inputs, outputs)
        demo.load(mock_backend, inputs, outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch()
