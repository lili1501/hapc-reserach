"""HAPC demo interface (Gradio).

Two backends with the same screen:

* REAL (default when --model is given and a GPU is available): runs Llama with
  KVPress. Past questions are replayed from the dataset, their real attention is
  recorded, the document's KV cache is compressed with the chosen method, and
  your question is answered from the compressed cache and from the full cache.
* MOCK (no --model, e.g. on a laptop): same layout, but attention is mocked with
  word overlap and no model is called. Clearly labeled on screen.

    python ui/app.py --model /blue/<group>/<user>/models/Llama-3.2-3B-Instruct    # real, on a GPU node
    python ui/app.py --model ... --warm   # also read every sample document at startup
    python ui/app.py                                                            # mock
Then open http://127.0.0.1:7860 (VS Code forwards the port automatically on HiPerGator).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hapc.data import Question, load_quality, load_squad, make_stream  # noqa: E402
from hapc.metrics import parse_choice  # noqa: E402
from hapc.scoring import HistoryScorer, keep_mask, normalize  # noqa: E402

METHODS = {"Full cache": "full", "Expected Attention": "prior", "SnapKV-last-N": "snapkv",
           "HAPC (history + prior)": "hapc"}
METHOD_NOTE = {"full": "no compression (reference)", "prior": "query-agnostic: ignores past questions",
               "snapkv": "attention of the last 8 past questions", "hapc": "decayed history blended with the prior"}
KEPT_RGB = "16,150,110"


def load_docs() -> dict:
    sample = ROOT / "data" / "sample"
    docs = load_squad(sample / "squad_sample.json") + load_quality(sample / "quality_sample.jsonl")
    return {f"{d.title}  ·  {'SQuAD' if d.source == 'squad' else 'QuALITY'}, {len(d.questions)} questions": d
            for d in docs}


DOCS = load_docs()


def spans_html(pieces: list[tuple[str, float]]) -> str:
    """Highlighted document. Shares are bucketed into 5 levels and equal neighbours merged,
    which keeps the page small even for very long documents."""
    out, cur, buf = [], None, []
    for txt, sh in pieces:
        lvl = 0 if sh <= 0 else 1 + min(3, int(sh * 4))
        if lvl != cur and buf:
            out.append(f'<span class="k{cur}">{html.escape("".join(buf))}</span>')
            buf = []
        cur = lvl
        buf.append(txt)
    if buf:
        out.append(f'<span class="k{cur}">{html.escape("".join(buf))}</span>')
    return '<div class="docview">' + "".join(out) + "</div>"


def _score_plot(scores_1d: np.ndarray, share_1d: np.ndarray, xlabel: str):
    bins = min(140, len(scores_1d))
    idx = np.array_split(np.arange(len(scores_1d)), bins)
    sc = np.array([scores_1d[i].mean() for i in idx])
    sh = np.array([share_1d[i].mean() for i in idx])
    fig, ax = plt.subplots(figsize=(8.6, 2.5))
    colors = [(0.06, 0.59, 0.43, 0.25 + 0.75 * s) if s > 0 else (0.82, 0.84, 0.87, 1) for s in sh]
    ax.bar(range(bins), sc, color=colors, width=1.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("importance score", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(-0.5, bins - 0.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- mock backend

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
    if method == "full":
        score, keep = np.ones(len(sents)), 1.0
    elif method == "prior":
        score = prior
    else:
        sc = (HistoryScorer("window", window=8) if method == "snapkv"
              else HistoryScorer("decay", lam=0.9, prior=prior, n0=10))
        for q in past:
            sc.update(mock_attention(q.text, sents))
        score = sc.score() if sc.n or sc.prior is not None else prior
    mask = keep_mask(score, keep, n_sink=1)
    pieces = [(sent + " ", 1.0 if m else 0.0) for sent, m in zip(sents, mask)]
    n_tok = int(len(doc.text.split()) * 1.3)
    full_mb = n_tok * (2 * 28 * 8 * 128 * 2) / 1e6
    fig = _score_plot(np.asarray(score, float), mask.astype(float), "sentence position in document")
    q_text = question.strip() or "(mock mode: type a question)"
    return {"mode": "mock", "method": method, "keep_pct": keep * 100, "full_mb": full_mb, "kept_mb": full_mb * keep,
            "saved_pct": 100 * (1 - keep), "q_att": None, "t_comp": None, "t_full": None, "n_hist": len(past),
            "alpha": None, "question": q_text, "gold": None, "comp_ans": "(mock: no model loaded)",
            "full_ans": "(mock: no model loaded)", "comp_ok": None, "full_ok": None,
            "doc_html": spans_html(pieces), "fig": fig, "past": list(enumerate((q.text for q in past[-10:]),
                                                                              max(1, len(past) - 9)))}


# --------------------------------------------------------------------------- real backend

class RealBackend:
    """Llama + KVPress. Caches the full-cache prefill and replayed history attention per document."""

    def __init__(self, model: str, device: str = "cuda", params: str | None = None):
        import torch  # noqa: F401
        from hapc import runner
        self.R = runner
        self.pipe = runner.load_pipeline(model, device=device)
        self.p = {"lam": 0.9, "n0": 10.0, "prior_transform": "shift", "blend": "linear"}
        if params and Path(params).exists():
            self.p.update({k: v for k, v in json.loads(Path(params).read_text()).items() if k in self.p})
        self.bpt = runner.kv_bytes_per_token(self.pipe.model)
        self.docs = {}
        self.model_name = Path(model).name

    def _doc(self, key):
        if key not in self.docs:
            doc = DOCS[key]
            state = self.R.prepare_document(self.pipe, doc, self.p["prior_transform"])
            stream = make_stream(doc, "skewed" if doc.source == "squad" else "shuffled", seed=0)
            self.docs[key] = {"doc": doc, "state": state, "stream": stream, "attn": [],
                              "templated": self.R._templated_context(self.pipe, state.context)}
        return self.docs[key]

    def __call__(self, doc_key, method, keep_pct, n_past, question):
        import torch
        from kvpress.utils import compute_n_kept
        from hapc.presses import PrecomputedScorePress
        from hapc.scoring import protect, retained_mass

        d = self._doc(doc_key)
        st, n, keep = d["state"], int(n_past), keep_pct / 100
        n = min(n, len(d["stream"]) - 1)
        while len(d["attn"]) < n:
            d["attn"].append(self.R.attention_of(self.pipe, st, d["stream"][len(d["attn"])]))
        hist = d["attn"][:n]
        if question.strip():
            q, gold = Question(qid="user", text=question.strip()), None
        else:
            q = d["stream"][n]
            gold = q.answers or ([q.options[q.gold]] if q.options else None)

        if method == "full":
            scores, keep = np.ones_like(st.prior), 1.0
        elif method == "prior":
            scores = st.prior
        elif method == "snapkv":
            scores = self.R.history_scores("snapkv_last_n", hist, st.prior) if hist else st.prior
        else:
            scores = self.R.history_scores("hapc", hist, st.prior, self.p["lam"], 8, self.p["n0"], self.p["blend"])
        scores = protect(scores, 4)
        T = st.context_ids.shape[1]
        n_kept = T if keep >= 1 else compute_n_kept(T, 1 - keep)
        mask = np.zeros_like(scores, dtype=bool)
        top = np.argpartition(-scores, n_kept - 1, axis=-1)[..., :n_kept]
        np.put_along_axis(mask, top, True, axis=-1)
        share = mask.mean(axis=(0, 1))

        t0 = time.time()
        full_ans = self.R.answer(self.pipe, st.context, [q])[0]
        t1 = time.time()
        press = None if keep >= 1 else PrecomputedScorePress(compression_ratio=1 - keep, scores=torch.from_numpy(scores))
        comp_ans = self.R.answer(self.pipe, st.context, [q], press)[0]
        t2 = time.time()
        q_att = self.R.attention_of(self.pipe, st, q)
        kept_att = retained_mass(mask, q_att)

        tpl, a0, a1 = d["templated"], st.doc_start, st.doc_start + len(d["doc"].text)
        pieces, doc_idx = [], []
        for i, (s_, e_) in enumerate(st.token_offsets):
            if e_ <= a0 or s_ >= a1:
                continue
            doc_idx.append(i)
            pieces.append((tpl[s_:e_], float(share[i])))
        doc_idx = np.array(doc_idx) if doc_idx else np.arange(T)
        fig = _score_plot(normalize(scores).mean(axis=(0, 1))[doc_idx], share[doc_idx], "position in document (tokens)")
        g = gold[0] if gold else None
        return {"mode": "real", "method": method, "keep_pct": keep * 100, "full_mb": T * self.bpt / 1e6,
                "kept_mb": n_kept * self.bpt / 1e6, "saved_pct": 100 * (1 - n_kept / T), "q_att": kept_att,
                "t_full": t1 - t0, "t_comp": t2 - t1, "n_hist": len(hist),
                "alpha": self.p["n0"] / (self.p["n0"] + len(hist)) if method == "hapc" else None,
                "question": q.text, "gold": g,
                "comp_ans": comp_ans.strip(), "full_ans": full_ans.strip(),
                "comp_ok": bool(self.R.grade(q, comp_ans)["correct"]) if gold else None,
                "full_ok": bool(self.R.grade(q, full_ans)["correct"]) if gold else None,
                "options": q.options if (gold and q.options) else None, "gold_idx": q.gold if q.options else None,
                "doc_html": spans_html(pieces), "fig": fig,
                "past": list(enumerate((x.text for x in d["stream"][:n][-10:]), max(1, n - 9)))}


# --------------------------------------------------------------------------- rendering

def _card(label, value, sub=""):
    return (f'<div class="metric"><div class="m-label">{label}</div><div class="m-value">{value}</div>'
            f'<div class="m-sub">{sub}</div></div>')


def render(r: dict):
    """Turn a backend result into the four HTML blocks + plot shown on screen."""
    mock = r["mode"] == "mock"
    metrics = '<div class="metrics">' + "".join([
        _card("KV memory", f'{r["kept_mb"]:,.0f} MB',
              f'of {r["full_mb"]:,.0f} MB full · <b>{r["saved_pct"]:.0f}% saved</b>' + (" (estimate)" if mock else "")),
        _card("Attention kept", "–" if r.get("q_att") is None else f'{100 * r["q_att"]:.0f}%',
              "share of this question's attention on kept tokens"),
        _card("Answer time", "–" if r.get("t_comp") is None else f'{r["t_comp"]:.2f} s',
              "compressed" + ("" if r.get("t_full") is None else f' · full {r["t_full"]:.2f} s')),
        _card("Past questions used", f'{r["n_hist"]}',
              "HAPC prior weight α = %.2f" % r["alpha"] if r.get("alpha") is not None else METHOD_NOTE[r["method"]]),
    ]) + "</div>"

    gold = r.get("gold")
    opts = r.get("options")

    def show(ans):
        """For multiple-choice questions, add the option text to the number the model answered."""
        if opts:
            c = parse_choice(ans, len(opts))
            if c is not None:
                return f"{html.escape(ans)} <span class='opt-txt'>→ {html.escape(opts[c])}</span>"
        return html.escape(ans)
    opts_html = ("" if not opts else '<ol class="opts">' + "".join(
        f'<li class="{"gold-opt" if i == r.get("gold_idx") else ""}">{html.escape(o)}</li>' for i, o in enumerate(opts))
        + "</ol>")

    def verdict(ok):
        if ok is None:
            return ""
        return '<span class="pill ok">matches gold</span>' if ok else '<span class="pill bad">misses gold</span>'
    qa = (f'<div class="qa"><div class="q-row"><span class="q-label">Question</span><span class="q-text">'
          f'{html.escape(r["question"])}</span>'
          + (f'<span class="gold">gold: {html.escape(gold)}</span>' if gold else "")
          + '</div>' + opts_html + '<div class="answers">'
          f'<div class="ans main"><div class="a-head"><span>Answer · compressed cache '
          f'({r["keep_pct"]:.0f}% kept)</span>{verdict(r.get("comp_ok"))}</div>'
          f'<div class="a-text">{show(r["comp_ans"])}</div></div>'
          f'<div class="ans"><div class="a-head"><span>Answer · full cache</span>{verdict(r.get("full_ok"))}</div>'
          f'<div class="a-text">{show(r["full_ans"])}</div></div></div></div>')
    legend = ('<div class="legend"><span class="k4">&nbsp;kept in most heads&nbsp;</span>'
              '<span class="k2">&nbsp;kept in some heads&nbsp;</span><span class="k0">dropped</span>'
              + (' · <i>mock mode: word overlap, not real attention</i>' if mock else "") + "</div>")
    past = r["past"]
    past_html = ('<div class="past">' + ("".join(f'<div class="past-q"><span>{i}</span>{html.escape(t)}</div>'
                                                for i, t in past) if past else
                                        '<div class="empty">No past questions yet: a cold start uses the prior only.</div>')
                 + "</div>")
    return metrics, qa, legend + r["doc_html"], r["fig"], past_html


CSS = """
.gradio-container {max-width: 1380px !important; margin: auto; background: #f6f7fb;}
footer {display: none !important;}
.hero {display:flex; align-items:center; justify-content:space-between; padding:14px 20px; border-radius:14px;
       background: linear-gradient(110deg, #1e1b4b 0%, #3730a3 55%, #0f766e 100%); color:#fff; margin-bottom:4px;}
.hero h1 {font-size:21px; margin:0; font-weight:700; color:#fff; letter-spacing:-.01em;}
.hero p {margin:3px 0 0; font-size:13.5px; color:#c7d2fe;}
.badge {font-size:12px; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,.14);
        border:1px solid rgba(255,255,255,.3); white-space:nowrap; color:#fff;}
.badge.mock {background:#f59e0b; border-color:#f59e0b; color:#1f2937;}
.side {background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:6px 6px 10px !important;}
.side-title {font-size:12px; font-weight:700; letter-spacing:.08em; color:#6b7280; text-transform:uppercase; padding:6px 8px 0;}
.hint {font-size:12px; color:#6b7280; padding:0 8px; line-height:1.45;}
.metrics {display:grid; grid-template-columns:repeat(4,1fr); gap:10px;}
.metric {background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 14px;}
.m-label {font-size:11.5px; font-weight:600; color:#6b7280; text-transform:uppercase; letter-spacing:.05em;}
.m-value {font-size:24px; font-weight:700; color:#111827; margin-top:2px;}
.m-sub {font-size:12px; color:#6b7280; margin-top:1px;}
.qa {background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:12px 14px;}
.q-row {display:flex; flex-wrap:wrap; align-items:baseline; gap:8px; margin-bottom:10px;}
.q-label {font-size:11.5px; font-weight:700; color:#4338ca; text-transform:uppercase; letter-spacing:.05em;}
.q-text {font-size:15px; color:#111827; font-weight:500;}
.gold {font-size:12.5px; background:#fef3c7; color:#92400e; padding:2px 9px; border-radius:999px;}
.answers {display:grid; grid-template-columns:1fr 1fr; gap:10px;}
.ans {border:1px solid #e5e7eb; border-radius:10px; padding:9px 12px; background:#fafafa;}
.ans.main {border-color:#a5b4fc; background:#eef2ff;}
.a-head {display:flex; justify-content:space-between; align-items:center; font-size:12px; color:#4b5563; font-weight:600;}
.a-text {font-size:16px; color:#111827; margin-top:5px; min-height:22px;}
.pill {font-size:11px; padding:2px 8px; border-radius:999px; font-weight:600;}
.pill.ok {background:#d1fae5; color:#065f46;} .pill.bad {background:#fee2e2; color:#991b1b;}
.docview {max-height:330px; overflow-y:auto; line-height:1.65; font-size:14px; padding:10px 14px;
          border:1px solid #e5e7eb; border-radius:10px; background:#fff; color:#111827;}
.k0 {color:#9ca3af;} .k1 {background:rgba(16,150,110,.18);} .k2 {background:rgba(16,150,110,.32);}
.k3 {background:rgba(16,150,110,.42);} .k4 {background:rgba(16,150,110,.55);}
.legend {font-size:12px; color:#4b5563; margin:2px 0 8px; display:flex; gap:10px; align-items:center;}
.legend span {border-radius:4px; padding:1px 4px;}
.past {max-height:330px; overflow-y:auto;}
.past-q {display:flex; gap:10px; padding:7px 4px; border-bottom:1px solid #f0f1f4; font-size:14px; color:#111827;}
.past-q span {color:#9ca3af; min-width:26px; text-align:right; font-variant-numeric:tabular-nums;}
.empty {color:#6b7280; font-size:14px; padding:12px;}
.opts {margin:0 0 10px 18px; padding:0; font-size:13px; color:#374151; columns:2; column-gap:24px;}
.opts li {margin:1px 0;} .gold-opt {color:#92400e; font-weight:600;}
.opt-txt {font-size:13px; color:#4b5563;}
.foot {text-align:center; font-size:12px; color:#9ca3af; margin-top:4px;}
"""

FORCE_LIGHT = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"""

EMPTY_METRICS = ('<div class="metrics">' + "".join(_card(a, "–", b) for a, b in [
    ("KV memory", "after compression"), ("Attention kept", "share on kept tokens"),
    ("Answer time", "compressed vs. full"), ("Past questions used", "replayed from the dataset")]) + "</div>")
EMPTY_QA = ('<div class="qa"><div class="empty">Choose a document and a method, then press <b>Ask</b>. '
            'Leave the question empty to replay the next dataset question and see its gold answer. '
            'The first question on a new document takes longer: the model reads the whole document once.</div></div>')


def build_demo(backend, real: bool):
    import gradio as gr

    def run(doc_key, method_label, keep_pct, n_past, question):
        r = backend(doc_key, METHODS[method_label], keep_pct, n_past, question)
        return render(r)

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="lg",
                           font=["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"]).set(
        block_title_background_fill="none", block_title_padding="0", block_title_text_color="*neutral_700",
        block_title_text_weight="600", block_label_background_fill="none")
    style = {"theme": theme, "css": CSS, "js": FORCE_LIGHT}
    major = int(gr.__version__.split(".")[0])
    blocks_kw = {} if major >= 6 else style       # Gradio 6 takes theme/css/js in launch()
    badge = ('<span class="badge">Live model · Llama-3.2-3B-Instruct</span>' if real else
             '<span class="badge mock">MOCK mode · no model loaded</span>')
    with gr.Blocks(title="HAPC demo", **blocks_kw) as demo:
        gr.HTML(f'<div class="hero"><div><h1>HAPC · History-Aware KV Cache Compression</h1>'
                f'<p>Many users ask about the same long document. Keep only the parts of its KV cache '
                f'that past questions needed, and answer new questions from the small cache.</p></div>{badge}</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300, elem_classes="side"):
                gr.HTML('<div class="side-title">Settings</div>')
                doc = gr.Dropdown(list(DOCS), value=list(DOCS)[0], label="Shared document")
                method = gr.Radio(list(METHODS), value="HAPC (history + prior)", label="Compression method")
                keep = gr.Slider(10, 100, value=20, step=5, label="Memory budget (% of KV cache kept)")
                n_past = gr.Slider(0, 100, value=20, step=1, label="Past questions seen (N)")
                question = gr.Textbox(label="Your question", lines=2,
                                      placeholder="Leave empty to use the next dataset question")
                ask = gr.Button("Ask", variant="primary", size="lg")
                gr.HTML('<div class="hint">Past questions are replayed from the dataset. '
                        'Green text in the document view is what the compressed cache keeps.</div>')
            with gr.Column(scale=3):
                metrics = gr.HTML(EMPTY_METRICS)
                qa = gr.HTML(EMPTY_QA)
                with gr.Tabs():
                    with gr.Tab("What the cache keeps"):
                        text = gr.HTML()
                    with gr.Tab("Scores along the document"):
                        plot = gr.Plot(show_label=False)
                    with gr.Tab("Past questions"):
                        past = gr.HTML()
        gr.HTML('<div class="foot">HAPC · EEE6778 Fall 2026 · University of Florida</div>')
        inputs = [doc, method, keep, n_past, question]
        outputs = [metrics, qa, text, plot, past]
        ask.click(run, inputs, outputs)
        question.submit(run, inputs, outputs)
        if not real:
            demo.load(run, inputs, outputs)
    demo._hapc_launch_kw = style if major >= 6 else {}
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model folder or Hugging Face name; omit for mock mode")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--params", default=str(ROOT / "results" / "proxy_tune" / "selected_params.json"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--warm", action="store_true", help="read every sample document at startup (slower start, "
                    "fast first answers)")
    args = ap.parse_args()
    if args.model:
        backend, real = RealBackend(args.model, args.device, args.params), True
        if args.warm:
            for k in DOCS:
                t = time.time()
                backend._doc(k)
                print(f"prepared {k} in {time.time() - t:.1f} s", flush=True)
    else:
        backend, real = mock_backend, False
    demo = build_demo(backend, real)
    demo.queue().launch(server_name="127.0.0.1", server_port=args.port, **demo._hapc_launch_kw)
