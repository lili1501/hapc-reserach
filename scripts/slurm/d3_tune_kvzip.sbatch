#!/bin/bash
# D3 job 3: tune HAPC on REAL ACCURACY with KVzip as the starting guess (prior).
# Uses KVzip's own per-head budgets (--allocation prior). Same 10 tuning documents x 3 orders as job 1;
# results go into the same folder so all settings are compared together.
#SBATCH --job-name=hapc-d3-tunekvz
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
OUT=results/d3/tune_acc

run () {   # name lam n0 transform blend
  for S in skewed shuffled ordered; do
    python scripts/run_experiment.py --model $MODEL --dataset squad --split tune --n-docs 10 --stream $S \
        --checkpoints 0 20 --keeps 0.2 --lam $2 --n0 $3 --prior-transform $4 --blend $5 --prior kvzip --allocation prior \
        --agnostic --history-methods hapc --no-oracles --out $OUT/$1
  done
}

for N0 in 5 20 50; do
  run "kz_rank_n${N0}" 0.95 $N0 rank rank             # rank blend (scale-free)
  run "kz_rank_linear_n${N0}" 0.95 $N0 rank linear    # rank-transformed prior, linear blend
done

python scripts/select_by_accuracy.py --tune $OUT --keep 0.2 --n-history 20 --out $OUT/selected_params_all.json
