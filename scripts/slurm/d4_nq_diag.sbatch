#!/bin/bash
# DIAGNOSTIC: why doesn't history help on repeated NQ questions?
# Task 0: KVzip budgets (D3 setting) + oracles under KVzip's budgets + evidence-retention log.
# Task 1: HAPC-Alloc (history also moves the budgets, beta=1.0, mass) + evidence-retention log.
# Same 42 NQ eval pages and the same shuffled order as d4_nq_first (seed 0), so results pair up.
#SBATCH --job-name=d4_nq_diag
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
COMMON=(--model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42
        --stream shuffled --stream-seed 0 --n-future 10 --checkpoints 0 10 20 --keeps 0.1 0.2 0.3
        --params "$PARAMS" --agnostic kvzip --history-methods hapc --no-oracles --diagnose)
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python scripts/run_experiment.py "${COMMON[@]}" --oracle-alloc --out results/d4/nq_diag/prior
else
  python scripts/run_experiment.py "${COMMON[@]}" --allocation hapc --alloc-beta 1.0 --alloc-n0 5 --alloc-mode mass \
      --out results/d4/nq_diag/alloc_b1.0
fi
