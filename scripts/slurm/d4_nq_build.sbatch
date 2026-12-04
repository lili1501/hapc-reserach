#!/bin/bash
# Step 1+2: build the NQ workload, then measure the repeat share (the go/no-go number).
# Uses only the node's CPUs (no model); ~1-2 h for two passes over the 4 GB file.
# Copy any extra header lines (qos, mail) from your d3_*.sbatch files.
#SBATCH --job-name=d4_nq_build
# GPU account: change here, or override at submit time with  sbatch --account=<acct> ...
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
NQ=$NQ_DIR
pip install --quiet orjson || true   # faster JSON parsing (optional)

# Same length range as the SQuAD documents (3K-12K words). 40 questions = 20 history + 20 future.
python scripts/build_nq_workload.py \
  --input "$NQ/simplified-nq-train.jsonl.gz" \
  --out   "$NQ/nq_docs_3k12k.jsonl" \
  --min-questions 40 --min-words 3000 --max-words 12000

python scripts/nq_repeat_share.py \
  --docs "$NQ/nq_docs_3k12k.jsonl" \
  --history 20 50 --future 20 --seeds 5 --max-eval-docs 50 \
  --out results/d4/nq_repeat_share_3k12k

# Longer pages (up to ~32K tokens) for the long-context check later.
python scripts/build_nq_workload.py \
  --input "$NQ/simplified-nq-train.jsonl.gz" \
  --out   "$NQ/nq_docs_3k24k.jsonl" \
  --min-questions 40 --min-words 3000 --max-words 24000
python scripts/nq_repeat_share.py \
  --docs "$NQ/nq_docs_3k24k.jsonl" \
  --history 20 50 --future 20 --seeds 5 --max-eval-docs 50 \
  --out results/d4/nq_repeat_share_3k24k
