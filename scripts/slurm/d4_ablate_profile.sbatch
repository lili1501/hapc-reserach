#!/bin/bash
# STEP 2 of the HeadKV-style ablation: the SAME fixed head profile (learned on that dataset's tuning
# documents) for every evaluation document, instead of each document's own past questions.
# Same blend weight, same total memory. Methods: hapc and alloc_only.
# Tasks 0-3: NQ 42 pages (shuffled s0/s1/s2 + ordered); tasks 4-6: SQuAD 50 docs (3 orders).
#SBATCH --job-name=d4_ablate_profile
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-6%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
ALLOC=(--allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --params "$PARAMS"
       --agnostic kvzip --history-methods hapc alloc_only --no-oracles --keeps 0.1 0.2 0.3 --alloc-source profile)
NQ_S=(shuffled shuffled shuffled ordered); NQ_SEED=(0 1 2 0); SQ_S=(skewed shuffled ordered)
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -le 3 ]; then
  [ -f results/d4/head_profile_nq.json ] || { echo "build results/d4/head_profile_nq.json first"; exit 1; }
  python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
      --split eval --n-docs 42 --n-future 10 --stream "${NQ_S[$i]}" --stream-seed "${NQ_SEED[$i]}" \
      --checkpoints 0 10 20 "${ALLOC[@]}" --head-profile results/d4/head_profile_nq.json --out results/d4/ablate_profile_nq
else
  [ -f results/d4/head_profile_squad.json ] || { echo "build results/d4/head_profile_squad.json first"; exit 1; }
  python scripts/run_experiment.py --model "$MODEL" --dataset squad --split eval --n-docs 50 \
      --stream "${SQ_S[$((i - 4))]}" --checkpoints 0 20 50 "${ALLOC[@]}" \
      --head-profile results/d4/head_profile_squad.json --out results/d4/ablate_profile_squad
fi
