#!/bin/bash
# Retrieval-head scores for the HeadKV baseline, one model per task (needle trials on NQ TUNING pages).
# Output: results/heads/<model folder>_retrieval.npy (+ .json summary). A few minutes per model.
#SBATCH --job-name=d4_heads
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=04:00:00
#SBATCH --array=0-3%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
MODELS=(Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3 Mistral-Nemo-Instruct-2407)
export MODEL_NAME=${MODELS[$SLURM_ARRAY_TASK_ID]}
source scripts/slurm/d4_env.sh
python scripts/build_retrieval_heads.py --model "$MODEL" --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --out results/heads
