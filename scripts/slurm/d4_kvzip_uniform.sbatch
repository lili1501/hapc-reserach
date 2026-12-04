#!/bin/bash
# CONTROL: is KVzip's failure (NeMo long pages) and our gain really about KVzip's PER-HEAD BUDGETS?
# Same documents/questions as the main runs. Rows in each output:
#   kvzip   N=0 : KVzip as published (its own uneven per-head budgets from a global ranking)
#   hapc    N=0 : the SAME KVzip token scores, but every head gets an equal budget
#   hapc    N=5,10 : probe-guided token scores, equal budgets per head (tokens-only effect of probes)
# task i: model = i / 2 (3B, 8B, Mistral-7B, NeMo-12B), dataset = i % 2 (0 NQ, 1 SQuAD)
#SBATCH --job-name=d4_kvzip_uniform
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=24:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODELS=(Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3 Mistral-Nemo-Instruct-2407)
TAGS=(llama3b llama8b mistral7b nemo12b)
export MODEL_NAME=${MODELS[$((i / 2))]}; MTAG=${TAGS[$((i / 2))]}
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
if [ $((i % 2)) -eq 0 ]; then
  DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20); DTAG=nq
else
  DS=(--dataset squad --split eval --n-docs 50 --n-future 60); DTAG=squad
fi
python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" "${LIMIT[@]}" --params "$PARAMS" \
    --allocation uniform --pseudo-history generic --checkpoints 0 5 10 --history-methods hapc \
    --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0 --agnostic kvzip \
    --out "results/d4/kvzip_uniform_${MTAG}_${DTAG}"
