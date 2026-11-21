#!/bin/bash
# D3 idea 1: use the attention of past ANSWERS (not just past questions) as the history signal.
# Runs on the 10 TUNING documents x 3 orders (so the test documents stay untouched), with the tuned KVzip setting.
# Methods: hapc (question attention, as before), hapc_ans (answer tokens), hapc_qa (question + answer tokens),
#          hapc_no_prior_ans (answer attention alone, no KVzip prior), and KVzip itself.
#SBATCH --job-name=hapc-d3-ans
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=results/logs/%x_%A_%a.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
ORDERS=(skewed shuffled ordered)
S=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model $MODEL --dataset squad --split tune --n-docs 10 --stream $S \
    --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params results/d3/tune_acc/selected_params_all.json \
    --agnostic kvzip --history-methods hapc hapc_ans hapc_qa hapc_no_prior_ans --no-oracles \
    --out results/d3/answer_signal
