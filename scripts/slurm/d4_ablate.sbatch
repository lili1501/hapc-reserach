#!/bin/bash
# ABLATIONS with the tuned setting (HAPC-Alloc mass, beta 0.25, n0 5), evaluation documents.
# Methods: hapc (history moves budgets AND picks tokens) and alloc_only (history moves budgets,
# KVzip picks tokens).
# Tasks 0-3 : NQ 42 pages, orders shuffled s0/s1/s2 + ordered, few questions N = 1, 2, 5, 10, 20
# Tasks 4-6 : SQuAD 50 docs, orders skewed/shuffled/ordered,    N = 1, 2, 5, 20, 50
# Tasks 7-10: NQ, GENERIC template questions instead of real users (N = 5, 10)
# Tasks 11-13: SQuAD, GENERIC template questions (N = 5, 10)
#SBATCH --job-name=d4_ablate
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-13%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
ALLOC=(--allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --params "$PARAMS"
       --agnostic kvzip --history-methods hapc alloc_only --no-oracles --keeps 0.1 0.2 0.3)
NQ=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 10)
SQ=(--dataset squad --split eval --n-docs 50)
NQ_S=(shuffled shuffled shuffled ordered); NQ_SEED=(0 1 2 0); SQ_S=(skewed shuffled ordered)
i=$SLURM_ARRAY_TASK_ID
if   [ "$i" -le 3 ];  then python scripts/run_experiment.py --model "$MODEL" "${NQ[@]}" --stream "${NQ_S[$i]}" \
        --stream-seed "${NQ_SEED[$i]}" --checkpoints 0 1 2 5 10 20 "${ALLOC[@]}" --out results/d4/ablate_nq
elif [ "$i" -le 6 ];  then j=$((i - 4)); python scripts/run_experiment.py --model "$MODEL" "${SQ[@]}" --stream "${SQ_S[$j]}" \
        --checkpoints 0 1 2 5 20 50 "${ALLOC[@]}" --out results/d4/ablate_squad
elif [ "$i" -le 10 ]; then j=$((i - 7)); python scripts/run_experiment.py --model "$MODEL" "${NQ[@]}" --stream "${NQ_S[$j]}" \
        --stream-seed "${NQ_SEED[$j]}" --checkpoints 0 5 10 --pseudo-history generic "${ALLOC[@]}" \
        --out results/d4/ablate_generic_nq
else                       j=$((i - 11)); python scripts/run_experiment.py --model "$MODEL" "${SQ[@]}" --stream "${SQ_S[$j]}" \
        --checkpoints 0 5 10 --pseudo-history generic "${ALLOC[@]}" --out results/d4/ablate_generic_squad
fi
