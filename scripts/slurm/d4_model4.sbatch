#!/bin/bash
# 4th MODEL: the week-2 protocol (same settings, no retuning) on one more model, default Mistral-NeMo-12B.
#   part A : probes N = 5, 10 (hapc + alloc_only) + strong baselines + leak control
#   part B : remaining baselines incl. model-specific ones (unavailable ones are skipped and logged)
# task i: dataset = i / 2 (0 NQ, 1 SQuAD), part = i % 2 (0 A, 1 B)
#   sbatch scripts/slurm/d4_model4.sbatch
#   sbatch --export=ALL,M4_NAME=<folder>,M4_TAG=<short tag> scripts/slurm/d4_model4.sbatch
#SBATCH --job-name=d4_model4
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=24:00:00
#SBATCH --array=0-3%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODEL_NAME=${M4_NAME:-Mistral-Nemo-Instruct-2407}; MTAG=${M4_TAG:-nemo12b}   # not MODEL_NAME: sbatch copies your shell's
export MODEL_NAME
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass
        --params "$PARAMS" --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0
        --pseudo-history generic --checkpoints 0 5 10 "${LIMIT[@]}")
if [ $((i / 2)) -eq 0 ]; then
  DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20); DTAG=nq
else
  DS=(--dataset squad --split eval --n-docs 50 --n-future 60); DTAG=squad
fi
if [ $((i % 2)) -eq 0 ]; then
  python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --history-methods hapc alloc_only --leak-control \
      --agnostic kvzip expected_attention adakv_expected_attention criticalkv_ada compactor keydiff \
      --out "results/d4/week2_${MTAG}_A_${DTAG}"
else
  python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --history-methods hapc \
      --agnostic kvzip kvzap fastkvzip duo_attention snapkv_context_end pyramidkv_context_end tova knorm streaming_llm \
      --out "results/d4/week2_${MTAG}_B_${DTAG}"
fi
