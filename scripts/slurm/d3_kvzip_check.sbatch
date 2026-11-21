#!/bin/bash
# D3 job 2: quick check of HAPC with KVzip as the starting guess (prior), on 5 SQuAD evaluation documents.
# Compares KVzip alone, Expected Attention alone and HAPC(KVzip prior) at N = 0 and 20, keep 10% and 20%.
#SBATCH --job-name=hapc-d3-kvzcheck
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
python scripts/run_experiment.py --model $MODEL --dataset squad --split eval --n-docs 5 --stream skewed \
    --checkpoints 0 20 --keeps 0.1 0.2 --lam 0.95 --n0 20 --prior-transform softmax --blend rank --prior kvzip \
    --agnostic expected_attention kvzip --history-methods hapc --no-oracles --out results/d3/kvzip_check
