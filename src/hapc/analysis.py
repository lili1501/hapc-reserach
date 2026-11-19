"""Analysis helpers for experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AGNOSTIC = ("streaming_llm", "expected_attention", "kvzip")


# --------------------------------------------------------------------------- main run


def load_main(run_dir: str | Path) -> tuple[pd.DataFrame, list[dict]]:
    run_dir = Path(run_dir)
    rows = pd.read_csv(run_dir / "rows.csv")
    meta = [json.loads(line) for line in open(run_dir / "meta.jsonl")] if (run_dir / "meta.jsonl").exists() else []
    return rows, meta


def context_dependent(rows: pd.DataFrame) -> pd.DataFrame:
    """(doc, qid) pairs answered wrong closed-book and right with the full cache."""
    cb = rows[rows.method == "closed_book"].set_index(["doc", "qid"])["correct"]
    fc = rows[rows.method == "full_cache"].set_index(["doc", "qid"])["correct"]
    both = pd.concat({"closed": cb, "full": fc}, axis=1).dropna()
    both["context_dependent"] = (both.closed == 0) & (both.full == 1)
    return both.reset_index()


def restrict(rows: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    keep = pairs.loc[pairs.context_dependent, ["doc", "qid"]]
    return rows.merge(keep, on=["doc", "qid"])


def summary(rows: pd.DataFrame, metric: str = "correct") -> pd.DataFrame:
    g = rows.groupby(["method", "keep", "n_history"])[metric]
    return g.agg(["mean", "count"]).reset_index().rename(columns={"mean": metric})


def per_doc(rows: pd.DataFrame, method: str, keep: float, n: int, metric: str = "correct") -> pd.Series:
    sel = rows[(rows.method == method) & (rows.keep == keep) & (rows.n_history == n)]
    return sel.groupby("doc")[metric].mean()


def paired_bootstrap(a: pd.Series, b: pd.Series, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean of (a - b) over shared documents with a 95% bootstrap interval (resampling documents)."""
    d = (a - b).dropna()
    if len(d) == 0:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "n_docs": 0}
    rng = np.random.default_rng(seed)
    boots = rng.choice(d.values, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "n_docs": int(len(d))}


def best_agnostic(rows: pd.DataFrame, keep: float, metric: str = "correct") -> str | None:
    s = rows[(rows.method.isin(AGNOSTIC)) & (rows.keep == keep)].groupby("method")[metric].mean()
    return s.idxmax() if len(s) else None


def gap_closed(rows: pd.DataFrame, keep: float, n: int, oracle: str = "attention_oracle",
               method: str = "hapc", metric: str = "correct") -> float:
    """(method - best query-agnostic) / (oracle - best query-agnostic); 1 = matches the oracle."""
    ba = best_agnostic(rows, keep, metric)
    if ba is None:
        return np.nan
    m = rows[(rows.method == method) & (rows.keep == keep) & (rows.n_history == n)][metric].mean()
    o = rows[(rows.method == oracle) & (rows.keep == keep)][metric].mean()
    b = rows[(rows.method == ba) & (rows.keep == keep)][metric].mean()
    return float((m - b) / (o - b)) if o != b else np.nan


def popularity_labels(rows: pd.DataFrame, meta: list[dict], n: int) -> pd.DataFrame:
    """Label each future question 'popular' if its region was asked about in the first n history
    questions, else 'rare' (never asked before)."""
    lab = pd.DataFrame([{"doc": m["doc"], "qid": qid} for m in meta for qid in m["future_qids"]])
    reg = rows[["doc", "qid", "region"]].drop_duplicates()
    lab = lab.merge(reg, on=["doc", "qid"], how="left")
    seen_by_doc = {m["doc"]: set(m["history_regions"][:n]) for m in meta}
    lab["popularity"] = [("popular" if r in seen_by_doc.get(d, set()) else "rare") for d, r in zip(lab.doc, lab.region)]
    return lab


# --------------------------------------------------------------------------- proxy runs


def load_proxy(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    run_dir = Path(run_dir)
    rows = pd.read_csv(run_dir / "proxy_rows.csv")
    ovh = pd.read_csv(run_dir / "overhead.csv") if (run_dir / "overhead.csv").exists() else None
    return rows, ovh


def proxy_select(rows: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """One configuration per method: HAPC at the tuned (or default) parameters, others as run."""
    p = params or {"lam": 0.9, "n0": 10.0, "prior_transform": "shift", "blend": "linear"}
    parts = [rows[rows.method.isin(["prior", "attention_oracle", "first_query", "snapkv_last_n"])]]
    parts.append(rows[(rows.method == "hapc_no_prior") & (rows.lam == p["lam"])])
    parts.append(rows[(rows.method == "hapc") & (rows.lam == p["lam"]) & (rows.n0 == p["n0"]) &
                      (rows.prior_transform == p["prior_transform"]) & (rows.blend == p["blend"])])
    parts.append(rows[(rows.method == "hapc_no_decay") & (rows.n0 == p["n0"]) &
                      (rows.prior_transform == p["prior_transform"]) & (rows.blend == p["blend"])])
    return pd.concat(parts, ignore_index=True)


def expand_flat(df: pd.DataFrame, ns) -> pd.DataFrame:
    """Repeat N-independent methods (n_history == -1) at every N, for plotting against N."""
    flat = df[df.n_history == -1]
    rest = df[df.n_history != -1]
    reps = [flat.assign(n_history=n) for n in ns]
    return pd.concat([rest] + reps, ignore_index=True)


def sensitivity_table(rows: pd.DataFrame, keep: float = 0.2) -> pd.DataFrame:
    """Mean proxy score of HAPC for every (prior transform, blend, n0), averaged over lambda, N >= 1, streams."""
    h = rows[(rows.method == "hapc") & (rows.keep == keep) & (rows.n_history >= 1)]
    return h.pivot_table(index=["prior_transform", "blend"], columns="n0", values="retained", aggfunc="mean")
