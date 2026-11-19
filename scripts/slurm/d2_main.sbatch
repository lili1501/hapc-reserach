#!/bin/bash
# Deliverable 2, job A: tune HAPC on tuning documents (proxy), then the main run with real answers.
#SBATCH --job-name=hapc-d2-main
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=05:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh

# 1) "training": pick lambda, n0, prior transform, blend on 8 TUNING documents (no generation)
python scripts/run_proxy.py --model $MODEL --dataset squad --split tune --n-docs 8 \
    --streams skewed shuffled ordered --out results/proxy_tune
python scripts/select_params.py --proxy results/proxy_tune/proxy_rows.csv --keep 0.2 \
    --out results/proxy_tune/selected_params.json

# 2) main run on EVALUATION documents with real answers, using the frozen tuned parameters
python scripts/run_experiment.py --model $MODEL --dataset squad --stream skewed --split eval --n-docs 10 \
    --checkpoints 0 20 --keeps 0.1 0.2 --params results/proxy_tune/selected_params.json --out results/main
