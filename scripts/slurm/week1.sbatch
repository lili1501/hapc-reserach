#!/bin/bash
# Week-1 checks on HiPerGator: closed-book test + one KVPress baseline.
# Check the partition/GPU names for your allocation with `sinfo` or the UFRC docs.
#SBATCH --job-name=hapc-week1
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x_%j.out

set -euo pipefail
mkdir -p results/logs
module load conda
conda activate hapc
export HF_HOME=${HF_HOME:-/blue/$USER/hf_cache}   # keep model weights off the home quota

python scripts/download_data.py
python scripts/closed_book.py --dataset squad   --n-docs 40 --n-questions 30
python scripts/closed_book.py --dataset quality --n-docs 40 --n-questions 20
python scripts/run_baseline.py --press expected_attention --keep 0.2 --n-docs 5
