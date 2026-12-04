#!/bin/bash
# 15-minute check before d4_week2: both models load, probes work, and which model-specific baselines run.
# One SQuAD tuning document, keep 20%. Look for "[skip]" lines in the log.
#SBATCH --job-name=d4_week2_smoke
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
MODELS=(Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3); TAGS=(llama8b mistral7b)
export MODEL_NAME=${MODELS[$SLURM_ARRAY_TASK_ID]}
source scripts/slurm/d4_env.sh
python scripts/run_experiment.py --model "$MODEL" --hf-name "$HF_NAME" --dataset squad --split tune --n-docs 1 \
    --n-future 10 --stream shuffled --checkpoints 0 5 --keeps 0.2 --params "$PARAMS" \
    --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --pseudo-history generic \
    --history-methods hapc --no-oracles --agnostic kvzip kvzap fastkvzip duo_attention \
    --out "results/d4/week2_smoke_${TAGS[$SLURM_ARRAY_TASK_ID]}"
