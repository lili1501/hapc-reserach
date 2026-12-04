# D4: Natural Questions workload + HAPC-Alloc (wired into the runner)

Nothing that already works changes: with no new flags, `run_experiment.py` behaves exactly as in D3
(same documents, same orders, same methods).

## New flags in `scripts/run_experiment.py`

| Flag | Meaning |
|---|---|
| `--dataset nq --nq-docs <file>` | NQ pages built by `scripts/build_nq_workload.py` (same seed-0 shuffle, first 10 = tuning) |
| `--stream controlled --repeat-rate R` | Future questions: share R ask about an answer sentence already asked in the history, always by a *different* question; docs that can't reach R are listed in `<out>/skipped.txt` |
| `--stream-seed K` | Another question order (0 = the D2/D3 orders). Output folder gets `_seedK` |
| `--allocation hapc` | **HAPC-Alloc**: KVzip's per-head budgets, then shifted by history: `(1-β_n)·KVzip + β_n·history`, `β_n = β·n/(n+n0)`; same total memory |
| `--alloc-beta B --alloc-n0 N0 --alloc-mode {mass,coverage}` | HAPC-Alloc settings (default 0.5, 5, mass) |

For NQ, `skewed` falls back to `shuffled` (NQ questions are real queries, so shuffled order already has
real popularity) and `ordered` walks through the page (questions are sorted by position).

## What changed in the code

| File | Change |
|---|---|
| `src/hapc/runner.py` | `run_document(..., allocation="hapc", alloc_beta, alloc_n0, alloc_mode)`; per (method, N, keep) it logs β_n, share of slots moved, and a same-total check in `meta.jsonl` (`"alloc"`) |
| `src/hapc/alloc.py` | `alloc_budgets_from_history` (numpy in/out helper used by the runner) |
| `src/hapc/workloads.py` | `load_documents("nq", nq_docs=...)`, `stream_for(..., "controlled", repeat_rate, n_future)` |
| `src/hapc/repeat_streams.py` | Works with `data.Question` objects; `load_nq_as_documents` |
| `scripts/run_experiment.py` | The flags above; meta records `stream_seed` and the achieved repeat rate |
| `scripts/nq_cd_repeat.py` | Closed-book filter shares + repeat share on **context-dependent** questions only, from run outputs |
| `scripts/slurm/d4_env.sh` | All paths in one place (storage, env, NQ data, HF cache, MODEL, PARAMS) |

## Checks to do once

- `--allocation hapc --alloc-beta 0` must give the same predictions as `--allocation prior`.
- In `meta.jsonl`, every `alloc.log` entry has `"same_total": true`.
- `results/d3/tune_acc/selected_params_all.json` must exist in this repo (jobs stop if it doesn't).

## NQ data notes (report in the paper)

- Source: Google's Hugging Face copy of NQ (the Google Cloud bucket returns 403). CC BY-SA 3.0.
- Main workload `nq_docs_relaxed_q30.jsonl`: 52 pages (10 tune / 42 eval), 3K–48K words, ≥30 questions,
  table/list and multi-span answers kept, answers ≤16 words, no yes/no.
- Questions from other page revisions are placed by whole paragraph, else by unique answer sentence
  (`placed_by` field); 1,520 could not be placed (see the `.stats.json`).
- NQ answers are popular facts: report the closed-book / full / context-dependent shares, and the
  repeat share on context-dependent questions (`scripts/nq_cd_repeat.py`).

## Gemma-3 (added Dec 4)
- `src/hapc/gemma.py`: Gemma-3 mixes sliding-window and full-attention layers. Like the KVzip authors' code and
  KVPress, only the full-attention layers (every 6th) are scored and compressed; sliding-window layers are left
  untouched. All score / mask / budget arrays for Gemma have shape (full-attention layers, kv_heads, ctx).
- `KVzipAnyPress` = KVPress `KVzipPress` for every other model (identical code path); on Gemma-3 it scores only
  the full-attention layers, crops the reconstruction tokens after each chunk, and spreads the budget over those
  layers only. `HybridFullCache` stores the full context in every layer (so cropping restores it) but reports
  each layer's type, so Gemma sizes its masks correctly after pruning presses shorten the full layers.
- Gemma-3's rotary embedding needs a layer type that KVPress's Expected Attention does not pass; it now
  defaults to "full_attention" (the only layers KVPress compresses).
- Llama / Mistral results are unchanged: same press code, same caches, same `/ sqrt(head_dim)` scaling.
- Tests: `tests/test_gemma3.py` (needs tiny random models in /tmp; skipped otherwise).
- Jobs: `d4_gemma_heads` -> `d4_gemma_smoke` -> `d4_gemma` (16 tasks, tag gemma12b).
