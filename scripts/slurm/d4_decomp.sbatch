#!/bin/bash
# LAST EXPERIMENT - decomposition: which half of HAPC helps which base method?
# One run per (model, base, dataset) holds all four variants on the same documents and questions:
#   hapc N=0          base method alone (KVzip, or AdaKV with Expected Attention)
#   alloc_only N=5    budgets only : probe-adjusted per-head budgets, base method's token choices
#   tokens_only N=5   tokens only  : base method's own budgets, probe-blended token scores
#   hapc N=5          both (= HAPC)
# Same settings as the paper (5 generic probes, beta 0.25, n0 5, mass). No baselines (they are in the main runs).
# task i: model = i / 4 (3B, 8B, Mistral-7B, NeMo-12B); base = (i / 2) % 2 (0 KVzip, 1 AdaKV-EA); dataset = i % 2 (NQ, RULER-16K)
#SBATCH --job-name=d4_decomp
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=24:00:00
#SBATCH --array=0-15%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODELS=(Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3 Mistral-Nemo-Instruct-2407)
TAGS=(llama3b llama8b mistral7b nemo12b)
export MODEL_NAME=${MODELS[$((i / 4))]}; MTAG=${TAGS[$((i / 4))]}
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
if [ $(((i / 2) % 2)) -eq 0 ]; then BASE=(--prior kvzip --prior-alloc global); BTAG=kvzip
else BASE=(--prior expected_attention --prior-alloc adakv); BTAG=adakv; fi
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --params "$PARAMS" "${BASE[@]}" --allocation hapc --alloc-beta 0.25
        --alloc-n0 5 --alloc-mode mass --pseudo-history generic --history-methods hapc alloc_only tokens_only
        --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0 --agnostic)
if [ $((i % 2)) -eq 0 ]; then
  LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
  DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20
      --checkpoints 0 5 10 "${LIMIT[@]}"); DTAG=nq
else
  DS=(--dataset ruler --ruler-len 16384 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5); DTAG=ruler16k
fi
python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --out "results/d4/decomp_${BTAG}_${MTAG}_${DTAG}"
