#!/bin/bash
# WEEK 2: same protocol as week 1 on two more models, SAME settings (no retuning: beta 0.25 mass, n0 5,
# generic probes; D3 HAPC params), to show the method transfers across sizes and families.
#   models : Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 (32K window -> NQ pages > 30K tokens skipped)
#   part A : main method (generic probes N = 5, 10; hapc + alloc_only) + strong baselines
#   part B : remaining baselines incl. the model-specific ones (KVzap, FastKVzip, DuoAttention); KVzip in both
#            parts so each table pairs against KVzip. Unavailable presses are skipped and logged.
# task i: model = i / 4, dataset = (i / 2) % 2 (0 NQ, 1 SQuAD), part = i % 2 (0 A, 1 B)
#SBATCH --job-name=d4_week2
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODELS=(Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3); TAGS=(llama8b mistral7b)
export MODEL_NAME=${MODELS[$((i / 4))]}; MTAG=${TAGS[$((i / 4))]}
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass
        --params "$PARAMS" --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0
        --pseudo-history generic --checkpoints 0 5 10 "${LIMIT[@]}")
if [ $(((i / 2) % 2)) -eq 0 ]; then
  DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20); DTAG=nq
else
  DS=(--dataset squad --split eval --n-docs 50 --n-future 60); DTAG=squad
fi
if [ $((i % 2)) -eq 0 ]; then
  python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --history-methods hapc alloc_only \
      --agnostic kvzip expected_attention adakv_expected_attention criticalkv_ada compactor keydiff \
      --out "results/d4/week2_${MTAG}_A_${DTAG}"
else
  python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --history-methods hapc \
      --agnostic kvzip kvzap fastkvzip duo_attention snapkv_context_end pyramidkv_context_end tova knorm streaming_llm \
      --out "results/d4/week2_${MTAG}_B_${DTAG}"
fi
