#!/bin/bash
# FIRST NQ GPU RUN: closed-book + full cache (memorization filter), Expected Attention, KVzip,
# and HAPC with the KVzip prior and KVzip budgets (D3 tuned setting) on the 42 NQ evaluation pages.
# Tasks 0-2: shuffled order (= real popularity) with 3 different orders; task 3: page order (topic drift).
# NQ pages have ~37 questions (median), so: N = 10/20 history, 10 future questions.
#SBATCH --job-name=d4_nq_first
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS - copy it from the old repo (see INTEGRATION.md)"; exit 1; }
STREAMS=(shuffled shuffled shuffled ordered)
SEEDS=(0 1 2 0)
S=${STREAMS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
    --split eval --n-docs 42 --stream "$S" --stream-seed "$SEED" --n-future 10 \
    --checkpoints 0 10 20 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
    --agnostic expected_attention kvzip --history-methods hapc --no-oracles --out results/d4/nq_first
