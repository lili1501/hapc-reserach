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

set -eo pipefail          # no -u: conda's activate scripts use unset variables

# keep the environment and all downloads in /blue, not $HOME
export BLUE=/blue/eee6778/spriyadarshani
export PYTHONNOUSERSITE=True
export HF_HOME=$BLUE/cache/huggingface
export PIP_CACHE_DIR=$BLUE/cache/pip
export TORCH_HOME=$BLUE/cache/torch
export XDG_CACHE_HOME=$BLUE/cache/xdg
export TRITON_CACHE_DIR=$BLUE/cache/triton
export MPLCONFIGDIR=$BLUE/cache/matplotlib

module load conda
conda activate $BLUE/conda/envs/hapc

cd $BLUE/Final_Project_lili1501
nvidia-smi                 # log which GPU the job got

python scripts/download_data.py
python scripts/closed_book.py --dataset squad   --n-docs 40 --n-questions 30
python scripts/closed_book.py --dataset quality --n-docs 40 --n-questions 20
python scripts/run_baseline.py --press expected_attention --keep 0.2 --n-docs 5