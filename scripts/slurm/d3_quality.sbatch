#!/bin/bash
# D3 job 5: second dataset (QuALITY). Articles have only ~15-20 questions, so history is short (N up to 10)
# and 5 future questions are graded; QuALITY questions have no section labels, so only the shuffled order.
#SBATCH --job-name=hapc-d3-quality
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
python scripts/run_experiment.py --model $MODEL --dataset quality --split eval --n-docs 50 --stream shuffled \
    --n-future 5 --checkpoints 0 5 10 --keeps 0.1 0.2 0.3 \
    --params results/d3/tune_acc/chosen_params.json --out results/d3/quality
