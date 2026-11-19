"""Make the compact figures used in the IEEE preliminary report from results/.

    python scripts/make_report_figures.py --results results --out results/figures
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc import analysis as A  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 300,
                     "font.family": "sans-serif", "font.sans-serif": ["FreeSans", "Helvetica", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "legend.frameon": False})
C10, C20 = "#9cbbe0", "#1d5fb8"
NAMES = {"streaming_llm": "StreamingLLM", "expected_attention": "Expected Attention", "kvzip": "KVzip",
         "first_query": "First-query reuse", "snapkv_last_n": "SnapKV-last-N", "hapc": "HAPC (tuned)",
         "hapc_no_prior": "HAPC w/o prior", "hapc_no_decay": "HAPC w/o decay",
         "attention_oracle": "Attention oracle", "evidence_oracle": "Evidence oracle",
         "hapc_rankblend": "HAPC, prior on (rank blend)"}
HIST = ("first_query", "snapkv_last_n", "hapc", "hapc_no_prior", "hapc_no_decay", "hapc_rankblend")
STREAMS = ("skewed", "shuffled", "ordered")


def load_stream(R, stream):
    """Rows of one stream; for skewed, add the prior-ablation run (results/main_rankblend) as 'hapc_rankblend'."""
    rows, meta = A.load_main(R / "main" / f"squad_{stream}")
    extra = R / "main_rankblend" / f"squad_{stream}" / "rows.csv"
    if extra.exists():
        x = pd.read_csv(extra)
        x = x[x.method == "hapc"].assign(method="hapc_rankblend")
        rows = pd.concat([rows, x], ignore_index=True)
    return rows, meta


def acc(sub, m, k, nmax):
    return sub[(sub.method == m) & (sub.keep == k) & (sub.n_history == (nmax if m in HIST else 0))].correct.mean()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    R, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- main accuracy (context-dependent subset), horizontal bars
    rows, meta = load_stream(R, "skewed")
    sub = A.restrict(rows, A.context_dependent(rows))
    nmax = int(rows[rows.method == "hapc"].n_history.max())
    order = ["streaming_llm", "first_query", "snapkv_last_n", "expected_attention", "hapc_no_prior", "hapc",
             "hapc_no_decay", "hapc_rankblend", "kvzip", "evidence_oracle", "attention_oracle"]
    order = [m for m in order if m in set(sub.method)]
    val = {(m, k): sub[(sub.method == m) & (sub.keep == k) & (sub.n_history == (nmax if m in HIST else 0))].correct.mean()
           for m in order for k in (0.1, 0.2)}
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    y = np.arange(len(order))
    ax.barh(y + 0.2, [val[(m, 0.1)] for m in order], 0.4, color=C10, label="keep 10%")
    ax.barh(y - 0.2, [val[(m, 0.2)] for m in order], 0.4, color=C20, label="keep 20%")
    ax.set_yticks(y, [NAMES[m] for m in order])
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("HAPC (tuned)") or lab.get_text().startswith("HAPC, prior"):
            lab.set_fontweight("bold")
    ax.axvline(1.0, color="k", ls=":", lw=0.8, label="full cache (= 1 by definition)")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("accuracy on context-dependent questions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.32, -0.17), ncol=3, frameon=False, fontsize=6.3)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "report_main_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    # ---- popular vs. rare
    lab = A.popularity_labels(rows, meta, nmax)
    sp = sub.merge(lab[["doc", "qid", "popularity"]], on=["doc", "qid"])
    ms = [m for m in ["expected_attention", "snapkv_last_n", "hapc", "hapc_rankblend"] if m in set(sp.method)]
    short = {"expected_attention": "Expected\nAttention", "snapkv_last_n": "SnapKV-\nlast-N", "hapc": "HAPC\n(tuned)",
             "hapc_rankblend": "HAPC,\nprior on"}
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    x = np.arange(len(ms))
    for j, (pop, col) in enumerate([("popular", C20), ("rare", "#d0820b")]):
        v = [sp[(sp.method == m) & (sp.keep == 0.2) & (sp.n_history == (nmax if m in HIST else 0)) &
                (sp.popularity == pop)].correct.mean() for m in ms]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=col, label=f"{pop} sections")
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [short[m] for m in ms])
    ax.set_ylabel("accuracy @20%")
    ax.set_ylim(0, 0.72)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(out / "report_popular_rare.png")
    plt.close(fig)

    # ---- prior-blend sensitivity (proxy, tuning documents)
    pt, _ = A.load_proxy(R / "proxy_tune")
    h = pt[(pt.method == "hapc") & (pt.keep == 0.2) & (pt.n_history >= 1)]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for (tr, bl), lbl, sty in [(("shift", "linear"), "linear blend, shift prior", "-o"),
                               (("rank", "linear"), "linear blend, rank prior", "-s"),
                               (("softmax", "linear"), "linear, softmax prior (selected) = history only", "-^"),
                               (("shift", "rank"), "rank blend (any prior)", "--d")]:
        s = h[(h.prior_transform == tr) & (h.blend == bl)].groupby("n0").retained.mean()
        ax.plot(s.index, s.values, sty, ms=3, lw=1.2, label=lbl)
    nop = pt[(pt.method == "hapc_no_prior") & (pt.keep == 0.2) & (pt.n_history >= 1)].retained.mean()
    pri = pt[(pt.method == "prior") & (pt.keep == 0.2)].retained.mean()
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("prior strength $n_0$")
    ax.set_ylabel("future attention kept")
    ax.set_title(f"Proxy @20% (prior alone: {pri:.3f})")
    ax.legend(frameon=False, fontsize=6.2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "report_sensitivity.png")
    plt.close(fig)

    # ---- the three question orders at 20% kept
    ms3 = ["first_query", "snapkv_last_n", "expected_attention", "hapc", "kvzip"]
    cols = {"first_query": "#b9b9b9", "snapkv_last_n": "#7f7f7f", "expected_attention": C10, "hapc": C20,
            "kvzip": "#d0820b"}
    have = [st for st in STREAMS if (R / "main" / f"squad_{st}" / "rows.csv").exists()]
    stream_acc = {}
    for st in have:
        r, _ = load_stream(R, st)
        sb = A.restrict(r, A.context_dependent(r))
        stream_acc[st] = {m: float(acc(sb, m, 0.2, nmax)) for m in ms3}
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    w = 0.16
    for j, m in enumerate(ms3):
        v = [stream_acc[st][m] for st in have]
        ax.bar(np.arange(len(have)) + (j - 2) * w, v, w, color=cols[m], label=NAMES[m])
        if m == "hapc":
            for xi, vi in enumerate(v):
                ax.text(xi + (j - 2) * w, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=6)
    ax.set_xticks(np.arange(len(have)), have)
    ax.set_ylabel("accuracy @20%")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, ncol=3, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "report_streams.png", bbox_inches="tight")
    plt.close(fig)

    # ---- numbers for the report text
    summ = {"n_docs": int(rows.doc.nunique()), "n_future": int(len(A.context_dependent(rows))),
            "context_dependent": int(A.context_dependent(rows).context_dependent.sum()),
            "accuracy": {f"{m}@{k}": round(float(val[(m, k)]), 3) for m in order for k in (0.1, 0.2)}}
    for k in (0.1, 0.2):
        h = A.per_doc(sub, "hapc", k, nmax)
        for m in ["expected_attention", "kvzip", "streaming_llm", "snapkv_last_n", "first_query", "hapc_no_prior",
                  "hapc_no_decay"]:
            b = A.per_doc(sub, m, k, nmax if m in HIST else 0)
            summ[f"boot_hapc_minus_{m}@{k}"] = {kk: round(v, 3) if isinstance(v, float) else v
                                               for kk, v in A.paired_bootstrap(h, b).items()}
        if "hapc_rankblend" in set(sub.method):
            h2 = A.per_doc(sub, "hapc_rankblend", k, nmax)
            for m in ["expected_attention", "hapc"]:
                b = A.per_doc(sub, m, k, nmax if m in HIST else 0)
                summ[f"boot_rankblend_minus_{m}@{k}"] = {kk: round(v, 3) if isinstance(v, float) else v
                                                        for kk, v in A.paired_bootstrap(h2, b).items()}
        ea = val[("expected_attention", k)]
        for o in ["attention_oracle", "evidence_oracle"]:
            summ[f"gap_closed_vs_EA_{o}@{k}"] = round(float((val[("hapc", k)] - ea) / (val[(o, k)] - ea)), 3)
    summ["streams_at_0.2"] = {st: {m: round(v, 3) for m, v in d.items()} for st, d in stream_acc.items()}
    for st in have:
        r, _ = load_stream(R, st)
        sb = A.restrict(r, A.context_dependent(r))
        cd = A.context_dependent(r)
        summ[f"{st}_context_dependent"] = f"{int(cd.context_dependent.sum())}/{len(cd)}"
        h = A.per_doc(sb, "hapc", 0.2, nmax)
        for m in ["expected_attention", "snapkv_last_n", "first_query", "kvzip"]:
            b = A.per_doc(sb, m, 0.2, nmax if m in HIST else 0)
            summ[f"{st}_boot_hapc_minus_{m}@0.2"] = {kk: round(v, 3) if isinstance(v, float) else v
                                                    for kk, v in A.paired_bootstrap(h, b).items()}
    (out / "report_numbers.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
