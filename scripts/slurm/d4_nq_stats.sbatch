#!/bin/bash
# How many NQ pages have enough usable questions, by page length (one pass, ~5-10 min).
# Then rebuilds the 3K-24K workload with the new sentence-level revision matching.
#SBATCH --job-name=d4_nq_stats
# GPU account: change here, or override at submit time with  sbatch --account=<acct> ...
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
NQ=$NQ_DIR

python scripts/nq_page_stats.py --input "$NQ/simplified-nq-train.jsonl.gz" \
  --out results/d4/nq_page_stats.json

# Rebuild 3K-24K pages with sentence fallback, and a 30-question floor (N=10 or 20 history + 10-20 future)
python scripts/build_nq_workload.py \
  --input "$NQ/simplified-nq-train.jsonl.gz" \
  --out   "$NQ/nq_docs_3k24k_q30.jsonl" \
  --min-questions 30 --min-words 3000 --max-words 24000
python scripts/nq_repeat_share.py \
  --docs "$NQ/nq_docs_3k24k_q30.jsonl" \
  --history 10 20 --future 10 --seeds 5 \
  --out results/d4/nq_repeat_share_3k24k_q30
