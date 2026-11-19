# HAPC: History-Aware KV Cache Compression for Shared Prefixes

When many users ask questions about the same long document, an LLM server stores that document's
KV cache once and reuses it. The cache is large (for Llama-3.2-3B, about 115 KB per token in bf16, so
roughly 750 MB for a 6.5K-token article). **HAPC** shrinks it by keeping the parts of the document that
**past questions actually attended to**, blended with a query-agnostic prior while history is short, so new
questions are still answered correctly with a fraction of the memory.

The research question: *after N past questions on a document, does history-guided compression answer new
questions better than query-agnostic compression (KVzip, Expected Attention) and than simply reusing the last
N questions' attention (SnapKV-last-N), at tight budgets (10-20% kept)?*

**Preliminary report (IEEE format):** [docs/preliminary_report.pdf](docs/preliminary_report.pdf)

![architecture](docs/architecture.png)

## Repository layout

```
├── data/          sample data (raw downloads are git-ignored)
├── notebooks/     setup and evaluation notebooks
├── src/hapc/      method and experiment code
├── scripts/       command-line runs and Slurm jobs
├── ui/            Gradio interface
├── results/       outputs, figures, logs
├── docs/          diagrams, screenshots, report
└── tests/         unit tests
```

**Main source files (`src/hapc/`)**

| File | What it does |
|---|---|
| `data.py`, `workloads.py` | Load SQuAD/QuALITY, build question orders, split tuning/evaluation |
| `synthetic.py` | Synthetic documents with planted facts |
| `attention.py` | Hook that records each question's attention |
| `scoring.py` | HAPC scorer (decay + prior blend), SnapKV-last-N |
| `presses.py` | KVPress presses that apply the scores |
| `runner.py` | Runs all methods on one document |
| `metrics.py`, `analysis.py` | Accuracy, bootstrap intervals, popular vs. rare |

**Notebooks:** `setup.ipynb` checks the environment and data; `tuning_and_evaluation.ipynb` reproduces the tuning, sensitivity, accuracy, intervals and overhead results.

**Scripts:** `closed_book.py`, `run_proxy.py`, `select_params.py` and `run_experiment.py` run each step; `scripts/slurm/` has the HiPerGator jobs.

## Installation

**Requirements:** Python **3.10-3.12** (KVPress 0.5.5 depends on `fire<0.7`, which imports the `pipes`
module that Python 3.13 removed). A GPU is optional: the notebook, tests and UI run on a CPU; model
experiments need an NVIDIA GPU.

```bash
git clone https://github.com/UF-EEE6778-Fall2026/Final_Project_lili1501.git
cd Final_Project_lili1501
```

**Option A: venv**

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Option B: conda**

```bash
conda create -n hapc -c conda-forge python=3.11 -y
conda activate hapc
pip install -r requirements.txt
```

For model runs you also need access to `meta-llama/Llama-3.2-3B-Instruct` on Hugging Face
(accept Meta's license on the model page, then `hf auth login`). Data, the notebook, tests and the
interface in mock mode do **not** need this.

### Optional: running on a cluster (e.g., UF HiPerGator)

Load conda with `module load conda` before Option B. To keep the environment and downloads out of a small
home quota, point caches to your project storage first (for example in `~/.bashrc`):

```bash
export BLUE=/blue/<group>/<user>
export CONDA_PKGS_DIRS=$BLUE/conda/pkgs CONDA_ENVS_DIRS=$BLUE/conda/envs
export PIP_CACHE_DIR=$BLUE/cache/pip HF_HOME=$BLUE/cache/huggingface TORCH_HOME=$BLUE/cache/torch
export PYTHONNOUSERSITE=True         # ignore packages in ~/.local
```

GPU jobs are submitted with `sbatch scripts/slurm/<job>.sbatch` (edit the account, partition and paths at the top; see *How to run*).

## How to run

**Data, notebooks, tests (CPU is fine):**

```bash
python scripts/download_data.py                  # SQuAD + QuALITY into data/raw (about 55 MB)
jupyter nbconvert --to notebook --execute --inplace notebooks/setup.ipynb
pytest -q                                        # 20 unit tests
```

**Experiments (GPU).** Pass a local model folder or a Hugging Face name with `--model`.

```bash
# 1) closed-book memorization check + one KVPress baseline
python scripts/closed_book.py  --model $MODEL --dataset squad   --n-docs 40 --n-questions 30
python scripts/run_baseline.py --model $MODEL --press expected_attention --keep 0.2
# 2) "training": tune lambda, n0, prior transform and blend on TUNING documents (proxy metric, no generation)
python scripts/run_proxy.py     --model $MODEL --dataset squad --split tune --n-docs 8 --out results/proxy_tune
python scripts/select_params.py --proxy results/proxy_tune/proxy_rows.csv --keep 0.2
# 3) main runs with real answers on EVALUATION documents (30 per question order), frozen tuned parameters
for S in skewed shuffled ordered; do
  python scripts/run_experiment.py --model $MODEL --dataset squad --stream $S --n-docs 30 \
      --checkpoints 0 20 --keeps 0.1 0.2 --params results/proxy_tune/selected_params.json
done
# 4) prior test: HAPC with the prior kept on (rank blend), same documents
python scripts/run_experiment.py --model $MODEL --dataset squad --stream skewed --n-docs 30 \
    --checkpoints 0 20 --keeps 0.1 0.2 --lam 0.95 --n0 20 --prior-transform softmax --blend rank \
    --agnostic --history-methods hapc --no-oracles --out results/main_rankblend
# 5) tables and figures
jupyter nbconvert --to notebook --execute --inplace notebooks/tuning_and_evaluation.ipynb
python scripts/make_report_figures.py --results results --out results/figures
```

On HiPerGator the same steps are packaged as Slurm jobs (account `eee6778`, partition `hpg-b200`):
`week1.sbatch` (closed-book check and baseline), `d2_main.sbatch` (tuning and first main run),
`d2_more_docs.sbatch` (30 documents and the prior test), `d2_streams.sbatch` (shuffled and ordered orders),
`d2_proxy.sbatch` (proxy runs on evaluation, synthetic and QuALITY data). Shared setup is in
`scripts/slurm/env.sh`; logs go to `results/logs/`. Results are saved per document, so resubmitted jobs resume.

**Interface:**

```bash
python ui/app.py --model $MODEL          # real model (GPU); open http://127.0.0.1:7860
python ui/app.py --model $MODEL --warm   # also reads every sample document at startup (fast first answers)
python ui/app.py                         # mock mode without a model (labeled on screen)
```

![interface](docs/ui_hapc.png)

Pick a document, a method, the memory budget and the number of past questions, then press **Ask** (empty question = next dataset question, shown with its gold answer). The screen shows KV memory saved, the question's attention on kept tokens, both answers with a gold check (for multiple-choice questions, the options and the option each answer picked), and the document with kept text in green. `docs/ui_hapc_failure_example.png` shows a case where the compressed cache misses the answer.

## Datasets

* **SQuAD v1.1**: each Wikipedia article becomes one long shared document (490 articles, 98,169 questions,
  median about 170 questions per document). CC BY-SA 4.0.
* **QuALITY v1.0.1**: long articles (median about 4,750 words) with 4-option questions; 265 labeled articles,
  4,609 questions. Test answers are hidden and not used.
* **Synthetic**: RULER-style facts in filler text with exact answers and a controlled topic shift.

Details and licenses: [data/README.md](data/README.md).

## Current results

Preliminary runs: Llama-3.2-3B-Instruct, one B200 GPU, 30 SQuAD evaluation documents per question order,
20 future questions each, history methods after N = 20 past questions. Scored on context-dependent questions
(wrong without the document, right with the full cache; about 60%). Figures: `results/figures/report_*.png`;
all numbers: `results/figures/report_numbers.json`; details: `notebooks/tuning_and_evaluation.ipynb`.

Accuracy at 20% of the cache kept:

| Method | skewed | shuffled | ordered |
|---|---|---|---|
| First-query reuse | 0.281 | 0.248 | 0.232 |
| SnapKV-last-N (last 8 questions) | 0.358 | 0.291 | 0.319 |
| Expected Attention (HAPC's prior) | 0.377 | 0.339 | 0.241 |
| **HAPC (tuned)** | **0.396** | **0.305** | **0.333** |
| HAPC, prior kept on (rank blend) | 0.418 | - | - |
| KVzip | 0.814 | 0.821 | 0.846 |

* Closed-book check: SQuAD is 59% context-dependent (above the 50% rule), so it stays the main workload; QuALITY is 37%.
* History helps when past questions predict the next ones: HAPC beats Expected Attention by +0.112 when the topic
  drifts (ordered, 95% bootstrap interval [0.041, 0.184]); +0.025 on skewed (not significant); -0.025 on shuffled
  (not significant). It beats SnapKV-last-N on skewed (+0.043 [0.003, 0.087]) and first-query reuse on every order.
* KVzip is far ahead on every order (35-50 points). Next step: use KVzip as HAPC's prior.
* Tuning on the proxy picked a softmax prior that switched the prior off (same answers as HAPC without prior).
  With real answers, keeping the prior on was slightly better (+0.017, not significant) and helped rare sections.
* Fairness (skewed, 20%): tuned HAPC answers 46% on popular sections (EA 35%) but 32% on rare ones (EA 41%);
  with the prior on, rare sections rise to 38%.
* Overhead: recording one question's attention takes ~34-35 ms, vs ~51-67 ms to answer a question; prefill ~0.26 s.
* Compute: about 4.6 GPU-hours for this stage.

## Status and known issues

| Part | Status |
|---|---|
| Data loaders, streams, synthetic workload, evidence spans | done, tested |
| Scorer (decay, prior transforms, linear/rank blend), SnapKV-last-N | done, tested |
| Attention hook, KVPress presses | tested against eager attention on a tiny model; run on Llama-3.2-3B |
| Closed-book check, proxy tuning, main experiment (3 orders, 30 documents), prior test, overhead | done |
| Evaluation notebook (bootstrap intervals, popular vs. rare, overhead) | done |
| Gradio interface | connected to the real model; mock mode without a GPU |

Known issues:

* Results so far: one 3B model, SQuAD only with generation, 10% and 20% budgets, N = 20.
* KVPress 0.5.5 fails to import on Python 3.13 (its `fire<0.7` dependency imports the removed `pipes` module): use 3.10-3.12.
* History attention is collected while the full cache is still in memory (warm-up phase); after compression HAPC
  only sees attention on kept tokens.
* KVzip keeps a different number of tokens per head and is only exercised on real models, not in the tiny-model tests.
* The interface offers only the sample documents and replays dataset questions as the history.
* The longest sample documents are slow on their first question; start with `--warm` to read them at startup.
* The proxy metric (share of future attention kept) barely separates methods because attention sinks get most of the
  attention and are always kept; it chose a worse prior setting than real accuracy would. It needs to exclude sink
  tokens, or tuning should use real accuracy on the tuning documents.

## Author

Shesadree Priyadarshani · pshesadree151@gmail.com · University of Florida
