#!/bin/bash
# LEAK CONTROL: is any model answering from memory instead of the page?
# Same documents, stream and questions as the week-1 / week-2 main runs. For every future question:
# closed-book, full cache, and full cache with its evidence + every copy of the answer hidden
# (method context_removed). No compression methods here: scripts/leak_summary.py joins these rows onto the
# main runs and re-scores every method on the questions that can NOT be answered from memory.
# task i: model = i / 2 (3B, 8B, Mistral), dataset = i % 2 (0 NQ, 1 SQuAD)
#SBATCH --job-name=d4_leak
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --array=0-5%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODELS=(Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3); TAGS=(llama3b llama8b mistral7b)
export MODEL_NAME=${MODELS[$((i / 2))]}; MTAG=${TAGS[$((i / 2))]}
source scripts/slurm/d4_env.sh
LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
if [ $((i % 2)) -eq 0 ]; then
  DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20); DTAG=nq
else
  DS=(--dataset squad --split eval --n-docs 50 --n-future 60); DTAG=squad
fi
# --checkpoints 0 5 10 and seed 0 as in the main runs, so the same documents and future questions are drawn
python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${LIMIT[@]}" --stream shuffled --stream-seed 0 \
    --checkpoints 0 5 10 --prior expected_attention --agnostic --history-methods --no-oracles --leak-control \
    --out "results/d4/leak_${MTAG}_${DTAG}"
