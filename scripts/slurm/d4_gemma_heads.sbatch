#!/bin/bash
# Gemma-3-12B: retrieval-head scores for the HeadKV baseline and the head analysis (needle trials on NQ TUNING
# pages, same as d4_heads). Only Gemma's full-attention layers are scored (the only layers that are compressed).
# Output: results/heads/gemma-3-12b-it_retrieval.npy (+ .json). Run BEFORE d4_gemma (tasks 0-3 need it).
#SBATCH --job-name=d4_gemma_heads
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
export MODEL_NAME=gemma-3-12b-it
source scripts/slurm/d4_env.sh
python scripts/build_retrieval_heads.py --model "$MODEL" --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --out results/heads
