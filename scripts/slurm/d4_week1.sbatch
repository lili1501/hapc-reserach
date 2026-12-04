#!/bin/bash
# WEEK 1: baselines + probe-question robustness (Llama-3.2-3B, evaluation documents).
# Probe runs do not use real users, so one question order is enough; more future questions are graded
# instead (NQ 20, SQuAD 60). Every task keeps max checkpoint 10 so the same documents are used.
# Recommended method = HAPC-Alloc with probe questions (tuned beta 0.25, mass), methods hapc + alloc_only.
#  task 0 : NQ    main table: 9 query-agnostic baselines + generic probes (N = 5, 10)
#  task 1 : SQuAD main table: same
#  task 2-3: generic probes, N = 1, 3, 5, 10                 (NQ, SQuAD)
#  task 4-5: generic_b probes (different wording), N = 5, 10 (NQ, SQuAD)
#  task 6-7: task-description probe (TaskPress-style), N = 1 (NQ, SQuAD)
#  task 8-9: self-written probes (model writes its own questions), N = 5, 10 (NQ, SQuAD)
#SBATCH --job-name=d4_week1
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-9%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
ALLOC=(--allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --params "$PARAMS"
       --history-methods hapc alloc_only --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0)
NQ=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20)
SQ=(--dataset squad --split eval --n-docs 50 --n-future 60)
BASELINES=(streaming_llm expected_attention kvzip snapkv_context_end pyramidkv_context_end
           adakv_expected_attention criticalkv_ada keydiff knorm tova compactor)
i=$SLURM_ARRAY_TASK_ID
if [ $((i % 2)) -eq 0 ]; then DS=("${NQ[@]}"); TAG=nq; else DS=("${SQ[@]}"); TAG=squad; fi
case $((i / 2)) in
  0) python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${ALLOC[@]}" --pseudo-history generic \
        --checkpoints 0 5 10 --agnostic "${BASELINES[@]}" --out "results/d4/week1_main_${TAG}" ;;
  1) python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${ALLOC[@]}" --pseudo-history generic \
        --checkpoints 0 1 3 5 10 --agnostic kvzip --out "results/d4/week1_probe_generic_${TAG}" ;;
  2) python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${ALLOC[@]}" --pseudo-history generic_b \
        --checkpoints 0 5 10 --agnostic kvzip --out "results/d4/week1_probe_generic_b_${TAG}" ;;
  3) python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${ALLOC[@]}" --pseudo-history task \
        --checkpoints 0 1 10 --agnostic kvzip --out "results/d4/week1_probe_task_${TAG}" ;;
  4) python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${ALLOC[@]}" --pseudo-history self \
        --checkpoints 0 5 10 --agnostic kvzip --out "results/d4/week1_probe_self_${TAG}" ;;
esac
