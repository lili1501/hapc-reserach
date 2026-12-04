#!/bin/bash
# D3 job 6: second model (Llama-3.1-8B-Instruct) on SQuAD, settings frozen from the 3B tuning.
# 30 evaluation documents; the three question orders run in parallel as a job array.
#SBATCH --job-name=hapc-d3-8b
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=10:00:00
#SBATCH --array=0-2
#SBATCH --output=results/logs/%x_%A_%a.out
set -eo pipefail
export MODEL=/orange/parisa.rashidi/spriyadarshani/models/llama31_8b_instruct
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
ORDERS=(skewed shuffled ordered)
S=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model $MODEL --dataset squad --split eval --n-docs 30 --stream $S \
    --checkpoints 0 20 --keeps 0.1 0.2 --params results/d3/tune_acc/chosen_params.json --out results/d3/llama8b
