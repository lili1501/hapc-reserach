#!/bin/bash
# HAPC-Alloc with the TUNED setting (beta 0.25, mass, n0 5, no floor; chosen on SQuAD + NQ tuning docs)
# on the 42 NQ evaluation pages. Same 4 orders as d4_nq_first / nq_alloc (beta 1.0), so results pair up.
#SBATCH --job-name=d4_nq_main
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
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
BETA=0.25; MODE=mass; FLOOR=0
STREAMS=(shuffled shuffled shuffled ordered); SEEDS=(0 1 2 0)
S=${STREAMS[$SLURM_ARRAY_TASK_ID]}; SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
    --split eval --n-docs 42 --stream "$S" --stream-seed "$SEED" --n-future 10 \
    --checkpoints 0 10 20 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
    --allocation hapc --alloc-beta "$BETA" --alloc-n0 5 --alloc-mode "$MODE" --alloc-floor "$FLOOR" \
    --agnostic kvzip --history-methods hapc --no-oracles --out "results/d4/nq_alloc_b${BETA}"
