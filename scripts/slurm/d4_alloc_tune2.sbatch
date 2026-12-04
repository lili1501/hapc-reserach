#!/bin/bash
# HAPC-Alloc tuning, round 2 (TUNING documents only - never the evaluation pages).
# Tasks 0-8  : SQuAD tune (10 docs) x orders skewed/shuffled/ordered, configs
#              beta 0.1 | beta 0.35 | beta 1.0 + floor 0.5            -> results/d4/alloc_tune/
# Tasks 9-23 : NQ tune (10 pages) x shuffled seeds 0/1/2, configs
#              beta 0.1 | 0.25 | 0.5 | 1.0 | 1.0 + floor 0.5          -> results/d4/alloc_tune_nq/
# Mode = mass everywhere (mass and coverage gave the same SQuAD results in round 1).
#SBATCH --job-name=d4_alloc_tune2
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
#SBATCH --array=0-23%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 9 ]; then
  BETAS=(0.1 0.35 1.0); FLOORS=(0 0 0.5); ORDERS=(skewed shuffled ordered)
  c=$((i / 3)); B=${BETAS[$c]}; F=${FLOORS[$c]}; S=${ORDERS[$((i % 3))]}
  NAME="mass_b${B}"; [ "$F" != "0" ] && NAME="${NAME}_f${F}"
  python scripts/run_experiment.py --model "$MODEL" --dataset squad --split tune --n-docs 10 --stream "$S" \
      --checkpoints 0 20 50 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
      --allocation hapc --alloc-beta "$B" --alloc-n0 5 --alloc-mode mass --alloc-floor "$F" \
      --agnostic kvzip --history-methods hapc --no-oracles --out "results/d4/alloc_tune/${NAME}"
else
  j=$((i - 9))
  BETAS=(0.1 0.25 0.5 1.0 1.0); FLOORS=(0 0 0 0 0.5)
  c=$((j / 3)); B=${BETAS[$c]}; F=${FLOORS[$c]}; SEED=$((j % 3))
  NAME="mass_b${B}"; [ "$F" != "0" ] && NAME="${NAME}_f${F}"
  python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
      --split tune --n-docs 10 --stream shuffled --stream-seed "$SEED" --n-future 10 \
      --checkpoints 0 10 20 --keeps 0.1 0.2 0.3 --params "$PARAMS" \
      --allocation hapc --alloc-beta "$B" --alloc-n0 5 --alloc-mode mass --alloc-floor "$F" \
      --agnostic kvzip --history-methods hapc --no-oracles --out "results/d4/alloc_tune_nq/${NAME}"
fi
