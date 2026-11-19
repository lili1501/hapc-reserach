#!/bin/bash
# Deliverable 2, extra job B: the other two question orders, with real answers (30 documents each).
#SBATCH --job-name=hapc-d2-streams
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

for S in shuffled ordered; do
  python scripts/run_experiment.py --model $MODEL --dataset squad --stream $S --split eval --n-docs 30 \
      --checkpoints 0 20 --keeps 0.1 0.2 --params $P --out results/main
done
