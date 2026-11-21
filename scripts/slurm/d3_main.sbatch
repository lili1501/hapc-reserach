#!/bin/bash
# D3 job 4: main test on SQuAD with the chosen setting (Expected Attention prior, rank blend, n0 = 20).
# 50 evaluation documents; the three question orders run in parallel as a job array (one GPU each).
#SBATCH --job-name=hapc-d3-main
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=results/logs/%x_%A_%a.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
ORDERS=(skewed shuffled ordered)
S=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model $MODEL --dataset squad --split eval --n-docs 50 --stream $S \
    --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params results/d3/tune_acc/chosen_params.json --out results/d3/main
