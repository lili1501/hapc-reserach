#!/bin/bash
# D3 job 2b: HAPC with the KVzip prior AND KVzip's own per-head memory budgets (--allocation prior).
# Sanity check: with 0 past questions HAPC should now match KVzip. With 20 past questions: does history add to KVzip?
# 10 SQuAD evaluation documents, skewed order, keep 10% and 20%.
#SBATCH --job-name=hapc-d3-kvzcheck2
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
python scripts/run_experiment.py --model $MODEL --dataset squad --split eval --n-docs 10 --stream skewed \
    --checkpoints 0 20 --keeps 0.1 0.2 --lam 0.95 --n0 20 --prior-transform rank --blend rank \
    --prior kvzip --allocation prior \
    --agnostic expected_attention kvzip --history-methods hapc --no-oracles --out results/d3/kvzip_check_alloc
