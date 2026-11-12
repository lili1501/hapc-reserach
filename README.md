# HAPC: History-Aware KV Cache Compression for Shared Prefixes

When many users ask questions about the same long document, an LLM server stores that document's
KV cache once and reuses it. The cache is large (for Llama-3.2-3B, about 115 KB per token in bf16, so
roughly 750 MB for a 6.5K-token article). **HAPC** shrinks it by keeping the parts of the document that
**past questions actually attended to**, blended with a query-agnostic prior while history is short, so new
questions are still answered correctly with a fraction of the memory.

The research question: *after N past questions on a document, does history-guided compression answer new
questions better than query-agnostic compression (KVzip, Expected Attention) and than simply reusing the last
N questions' attention (SnapKV-last-N), at tight budgets (10-20% kept)?*

![architecture](docs/architecture.png)

## Repository layout

```
data/        sample/ (small offline samples), raw/ (downloaded, git-ignored), README.md
notebooks/   setup.ipynb: environment check, data loading, exploration, scorer check
src/hapc/    data.py        SQuAD/QuALITY loaders, question streams, history/future split
             synthetic.py   RULER-style synthetic workload with controlled drift
             scoring.py     HAPC history scorer (decay, prior blend), SnapKV-last-N, top-k
             metrics.py     EM / F1 / multiple-choice accuracy
             attention.py   question -> document attention per layer and KV head
             presses.py     KVPress presses: precomputed scores, prior capture
             runner.py      prompts, baselines, and the full per-document experiment
scripts/     download_data.py, closed_book.py (Week-1 check), run_baseline.py (Week-1 check)
             slurm/week1.sbatch for HiPerGator
ui/          app.py: Gradio interface placeholder (mock backend for now)
results/     figures from the notebook; experiment outputs go here
docs/        architecture and UI wireframe images, blueprint report source
tests/       unit tests (numpy-only + tiny random-model plumbing tests)
```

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
(accept Meta's license on the model page, then `huggingface-cli login`). Data, the notebook, tests and the
UI placeholder do **not** need this.

### Optional: running on a cluster (e.g., UF HiPerGator)

Load conda with `module load conda` before Option B. To keep the environment and downloads out of a small
home quota, point caches to your project storage first (for example in `~/.bashrc`):

```bash
export BLUE=/blue/<group>/<user>
export CONDA_PKGS_DIRS=$BLUE/conda/pkgs CONDA_ENVS_DIRS=$BLUE/conda/envs
export PIP_CACHE_DIR=$BLUE/cache/pip HF_HOME=$BLUE/cache/huggingface TORCH_HOME=$BLUE/cache/torch
export PYTHONNOUSERSITE=True         # ignore packages in ~/.local
```

GPU jobs are submitted with `sbatch scripts/slurm/week1.sbatch` (edit the paths and partition at the top).

## How to run

```bash
python scripts/download_data.py                  # SQuAD + QuALITY into data/raw (about 55 MB)
jupyter notebook notebooks/setup.ipynb           # or run headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/setup.ipynb
pytest -q                                        # unit tests
python ui/app.py                                 # interface placeholder at http://127.0.0.1:7860
```

Week-1 checks (need a GPU and Llama access):

```bash
python scripts/closed_book.py --dataset squad --n-docs 40 --n-questions 30   # memorization check
python scripts/closed_book.py --dataset quality --n-docs 40 --n-questions 20
python scripts/run_baseline.py --press expected_attention --keep 0.2          # one KVPress baseline
```

## Datasets

* **SQuAD v1.1**: each Wikipedia article becomes one long shared document (490 articles, 98,169 questions,
  median about 170 questions per document). CC BY-SA 4.0.
* **QuALITY v1.0.1**: long articles (median about 4,750 words) with 4-option questions; 265 labeled articles,
  4,609 questions. Test answers are hidden and not used.
* **Synthetic**: RULER-style facts in filler text with exact answers and a controlled topic shift.

Details and licenses: [data/README.md](data/README.md).

## Status

| Part | Status |
|---|---|
| Data loaders, question streams, synthetic workload | done, tested |
| HAPC scorer, baselines' scoring, metrics | done, tested |
| Attention collector and KVPress presses | done; checked on a tiny random Llama against eager attention |
| Closed-book check, KVPress baseline scripts | written; first real run on HiPerGator Nov 11-17 |
| Full experiment runner | written; plumbing-tested on the tiny model |
| Gradio interface | placeholder runs with mocked attention ([screenshot](docs/ui_placeholder_screenshot.png)); real backend by Dec 6 |

Model-side code has only been run on a tiny randomly initialized model so far, so it is checked for
correct shapes and attention math, not for answer quality.

## Author

Shesadree Priyadarshani · pshesadree151@gmail.com · University of Florida
