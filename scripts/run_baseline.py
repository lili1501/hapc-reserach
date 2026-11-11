"""Week-1 check 2: one KVPress baseline end to end on reused compressed caches.

The context is compressed ONCE, then every sampled question is answered from
that same compressed cache (the shared-prefix setting). Reports accuracy,
agreement with the full-cache answer, compressed cache size, and time.

    python scripts/run_baseline.py --press expected_attention --keep 0.2 --n-docs 5
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.data import download_all, load_quality, load_squad  # noqa: E402
from hapc.runner import QUERY_AGNOSTIC, answer, format_context, grade, load_pipeline  # noqa: E402


def kv_bytes(pipe, context: str, press) -> int:
    """Size of the (compressed) context cache in bytes."""
    ids = pipe.preprocess(context, [""], answer_prefix="", max_context_length=10**9)["context_ids"]
    cache = DynamicCache()
    ctx = press(pipe.model) if press is not None else torch.no_grad()
    with torch.no_grad(), ctx:
        pipe.model.model(input_ids=ids.to(pipe.model.device), past_key_values=cache)
    return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--press", choices=sorted(QUERY_AGNOSTIC), default="expected_attention")
    ap.add_argument("--keep", type=float, default=0.2, help="fraction of context KV entries kept")
    ap.add_argument("--dataset", choices=["squad", "quality"], default="squad")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--n-docs", type=int, default=5)
    ap.add_argument("--n-questions", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/baseline")
    args = ap.parse_args()

    paths = download_all(args.data_dir)
    docs = (load_squad(paths["squad_dev"], 3000, 12000) if args.dataset == "squad"
            else load_quality(paths["quality_dev"]))
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    pipe = load_pipeline(args.model)

    rows = []
    for doc in docs[: args.n_docs]:
        qs = rng.sample(doc.questions, min(args.n_questions, len(doc.questions)))
        ctx = format_context(doc)
        t0 = time.time()
        full = answer(pipe, ctx, qs, None)
        t1 = time.time()
        press = QUERY_AGNOSTIC[args.press](1 - args.keep)
        comp = answer(pipe, ctx, qs, press)
        t2 = time.time()
        full_b, comp_b = kv_bytes(pipe, ctx, None), kv_bytes(pipe, ctx, QUERY_AGNOSTIC[args.press](1 - args.keep))
        for q, f, c in zip(qs, full, comp):
            rows.append({"doc": doc.doc_id, "qid": q.qid, "full_pred": f, "comp_pred": c,
                         "agree_with_full": float(f.strip() == c.strip()),
                         **{f"full_{k}": v for k, v in grade(q, f).items()},
                         **{f"comp_{k}": v for k, v in grade(q, c).items()},
                         "full_kv_mb": full_b / 1e6, "comp_kv_mb": comp_b / 1e6,
                         "full_seconds": t1 - t0, "comp_seconds": t2 - t1})
        print(f"{doc.title}: KV {full_b / 1e6:.1f} MB -> {comp_b / 1e6:.1f} MB")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.press}_keep{args.keep}"
    df.to_csv(out / f"{tag}.csv", index=False)
    summary = {"press": args.press, "keep": args.keep, "n_questions": len(df),
               "full_correct": df.full_correct.mean(), "comp_correct": df.comp_correct.mean(),
               "agree_with_full": df.agree_with_full.mean(),
               "kv_mb_full": df.full_kv_mb.mean(), "kv_mb_compressed": df.comp_kv_mb.mean()}
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
