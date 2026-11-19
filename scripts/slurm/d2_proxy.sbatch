#!/bin/bash
# Deliverable 2, job B (runs in parallel with job A): proxy comparison on evaluation documents,
# all three question orders, plus synthetic and QuALITY; also records hook overhead.
#SBATCH --job-name=hapc-d2-proxy
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=05:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh

python scripts/run_proxy.py --model $MODEL --dataset squad --split eval --n-docs 10 \
    --streams skewed shuffled ordered --out results/proxy_eval
python scripts/run_proxy.py --model $MODEL --dataset synthetic --split eval --n-docs 4 \
    --streams ordered skewed shuffled --out results/proxy_synthetic
python scripts/run_proxy.py --model $MODEL --dataset quality --split eval --n-docs 10 \
    --streams shuffled --n-future 5 --checkpoints 0 2 5 10 --out results/proxy_quality
