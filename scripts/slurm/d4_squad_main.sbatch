#!/bin/bash
# HAPC-Alloc with the TUNED setting (beta 0.25, mass, n0 5, no floor) on the 50 SQuAD evaluation docs,
# same documents, orders, checkpoints and budgets as D3's main KVzip run (results/d3/main_kvzip).
#SBATCH --job-name=d4_squad_main
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
BETA=0.25; MODE=mass; FLOOR=0
ORDERS=(skewed shuffled ordered)
S=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model "$MODEL" --dataset squad --split eval --n-docs 50 --stream "$S" \
    --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
    --allocation hapc --alloc-beta "$BETA" --alloc-n0 5 --alloc-mode "$MODE" --alloc-floor "$FLOOR" \
    --agnostic kvzip --history-methods hapc --no-oracles --out "results/d4/squad_alloc_b${BETA}"
