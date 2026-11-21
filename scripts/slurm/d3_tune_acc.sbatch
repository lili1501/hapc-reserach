#!/bin/bash
# D3 step 2: tune HAPC on REAL ACCURACY (not the attention proxy).
# 12 settings x 10 tuning documents x 3 question orders, HAPC only (no baselines), keep 20%, N = 20.
#SBATCH --job-name=hapc-d3-tune
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/%x_%j.out
set -eo pipefail
source scripts/slurm/env.sh
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
OUT=results/d3/tune_acc

run () {   # name lam n0 transform blend
  for S in skewed shuffled ordered; do
    python scripts/run_experiment.py --model $MODEL --dataset squad --split tune --n-docs 10 --stream $S \
        --checkpoints 0 20 --keeps 0.2 --lam $2 --n0 $3 --prior-transform $4 --blend $5 \
        --agnostic --history-methods hapc --no-oracles --out $OUT/$1
  done
}

for N0 in 5 20 50; do
  for TR in softmax rank shift; do
    run "ea_${TR}_linear_n${N0}" 0.95 $N0 $TR linear
  done
  run "ea_rank_n${N0}" 0.95 $N0 softmax rank     # rank blend: the prior transform does not matter
done

python scripts/select_by_accuracy.py --tune $OUT --keep 0.2 --n-history 20 --out $OUT/selected_params.json
