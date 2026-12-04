#!/bin/bash
# HAPC-Alloc tuning on the 10 SQuAD TUNING documents (pick by real accuracy, as in D3).
# 3 orders x beta in {0.25, 0.5, 1.0} x mode in {mass, coverage} = 18 tasks, 4 at a time.
# Compare each config with KVzip and with allocation=prior from results/d3/tune_acc (same docs/orders).
#SBATCH --job-name=d4_alloc_tune
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --array=0-17%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
ORDERS=(skewed shuffled ordered); BETAS=(0.25 0.5 1.0); MODES=(mass coverage)
i=$SLURM_ARRAY_TASK_ID
S=${ORDERS[$((i % 3))]}; B=${BETAS[$(((i / 3) % 3))]}; M=${MODES[$((i / 9))]}
python scripts/run_experiment.py --model "$MODEL" --dataset squad --split tune --n-docs 10 --stream "$S" \
    --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
    --allocation hapc --alloc-beta "$B" --alloc-n0 5 --alloc-mode "$M" \
    --agnostic kvzip --history-methods hapc --no-oracles --out "results/d4/alloc_tune/${M}_b${B}"
