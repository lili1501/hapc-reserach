#!/bin/bash
# Week-1 checks: closed-book memorization test + one KVPress baseline end to end.
#SBATCH --job-name=hapc-week1
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail          # no -u: conda's activate scripts use unset variables
source scripts/slurm/env.sh

python scripts/download_data.py
python scripts/closed_book.py  --model $MODEL --dataset squad   --n-docs 40 --n-questions 30
python scripts/closed_book.py  --model $MODEL --dataset quality --n-docs 40 --n-questions 20
python scripts/run_baseline.py --model $MODEL --press expected_attention --keep 0.2 --n-docs 5
