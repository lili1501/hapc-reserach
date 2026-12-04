#!/bin/bash
# STEP 1 of the HeadKV-style ablation: log the per-head budget shares that history gives on the
# TUNING documents (NQ tune 10 pages x 3 orders, SQuAD tune 10 docs x 3 orders), N = 20.
# Then build one fixed head profile per dataset with scripts/build_head_profile.py.
#SBATCH --job-name=d4_profile_tune
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --array=0-5%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
ALLOC=(--allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --params "$PARAMS"
       --agnostic kvzip --history-methods hapc --no-oracles --keeps 0.1 0.2 0.3 --log-shares)
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -le 2 ]; then
  python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
      --split tune --n-docs 10 --n-future 10 --stream shuffled --stream-seed "$i" --checkpoints 0 20 \
      "${ALLOC[@]}" --out results/d4/profile_tune_nq
else
  SQ_S=(skewed shuffled ordered)
  python scripts/run_experiment.py --model "$MODEL" --dataset squad --split tune --n-docs 10 \
      --stream "${SQ_S[$((i - 3))]}" --checkpoints 0 20 "${ALLOC[@]}" --out results/d4/profile_tune_squad
fi
