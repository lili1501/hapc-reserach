#!/bin/bash
# Deliverable 2, extra job A: more evaluation documents (30) on the main stream, then a prior ablation.
#SBATCH --job-name=hapc-d2-more
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
P=results/proxy_tune/selected_params.json

# 1) main stream: 10 -> 30 evaluation documents (the first 10 are skipped: results append per document)
python scripts/run_experiment.py --model $MODEL --dataset squad --stream skewed --split eval --n-docs 30 \
    --checkpoints 0 20 --keeps 0.1 0.2 --params $P --out results/main

# 2) prior ablation: same documents, HAPC with a prior that is NOT switched off (rank blend, half prior at N=20)
python scripts/run_experiment.py --model $MODEL --dataset squad --stream skewed --split eval --n-docs 30 \
    --checkpoints 0 20 --keeps 0.1 0.2 --lam 0.95 --n0 20 --prior-transform softmax --blend rank \
    --agnostic --history-methods hapc --no-oracles --out results/main_rankblend
