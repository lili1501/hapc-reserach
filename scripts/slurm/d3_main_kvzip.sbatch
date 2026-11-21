#!/bin/bash
# D3 decisive run: HAPC with the KVzip prior and KVzip's per-head budgets, tuned setting (selected_params_all.json),
# on the SAME 50 evaluation documents x 3 orders as d3_main. Compared with KVzip itself on the same questions.
# Also runs "HAPC w/o prior" (history only, KVzip budgets) as an ablation.
#SBATCH --job-name=hapc-d3-mainkvz
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=results/logs/%x_%A_%a.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
ORDERS=(skewed shuffled ordered)
S=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python scripts/run_experiment.py --model $MODEL --dataset squad --split eval --n-docs 50 --stream $S \
    --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params results/d3/tune_acc/selected_params_all.json \
    --agnostic kvzip --history-methods hapc hapc_no_prior --no-oracles --out results/d3/main_kvzip
