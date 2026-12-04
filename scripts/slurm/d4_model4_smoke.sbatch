#!/bin/bash
# 15-minute check for a 4th model (default Mistral-Nemo-Instruct-2407, 12B, 128K, full attention):
# loads, KVzip + probes run, leak control runs, and which model-specific baselines are available.
#   sbatch scripts/slurm/d4_model4_smoke.sbatch                         (Mistral-NeMo)
#   sbatch --export=ALL,M4_NAME=<folder> scripts/slurm/d4_model4_smoke.sbatch
#SBATCH --job-name=d4_model4_smoke
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
export MODEL_NAME=${M4_NAME:-Mistral-Nemo-Instruct-2407}   # not MODEL_NAME: sbatch copies your shell's
source scripts/slurm/d4_env.sh
python scripts/run_experiment.py --model "$MODEL" --hf-name "$HF_NAME" --dataset squad --split tune --n-docs 1 \
    --n-future 10 --stream shuffled --checkpoints 0 5 --keeps 0.2 --params "$PARAMS" \
    --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --pseudo-history generic \
    --history-methods hapc --no-oracles --leak-control --agnostic kvzip kvzap fastkvzip duo_attention \
    --out "results/d4/model4_smoke_${MODEL_NAME}"
