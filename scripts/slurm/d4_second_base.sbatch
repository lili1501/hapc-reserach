#!/bin/bash
# SECOND BASE METHOD: is the probe adjustment a general principle, not a KVzip patch?
# Base = AdaKV with Expected Attention (its own per-head split: equal share per layer, heads compete inside a
# layer, 20% safeguard; matches kvpress AdaKVPress budgets exactly). Same probe settings as the main paper
# (5 generic probes, beta 0.25, n0 5, mass; no retuning). Rows per run:
#   hapc N=0      = AdaKV-EA (our implementation; compare with the kvpress adakv_expected_attention row)
#   hapc N=5,10   = AdaKV-EA + probes        alloc_only N = probe budgets, EA tokens
#   kvzip / expected_attention = references
# task i: model = i / 4 (3B, 8B, Mistral-7B, NeMo-12B); dataset = i % 4 (NQ, SQuAD, RULER-4K, RULER-16K)
#SBATCH --job-name=d4_second_base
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
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --params "$PARAMS" --prior expected_attention --prior-alloc adakv
        --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --pseudo-history generic
        --history-methods hapc alloc_only --log-shares --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled
        --stream-seed 0 --agnostic adakv_expected_attention expected_attention kvzip)
case $((i % 4)) in
  0) LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
     DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20
         --checkpoints 0 5 10 "${LIMIT[@]}"); DTAG=nq ;;
  1) DS=(--dataset squad --split eval --n-docs 50 --n-future 60 --checkpoints 0 5 10); DTAG=squad ;;
  2) DS=(--dataset ruler --ruler-len 4096 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5); DTAG=ruler4k ;;
  3) DS=(--dataset ruler --ruler-len 16384 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5); DTAG=ruler16k ;;
esac
python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --out "results/d4/adakv_${MTAG}_${DTAG}"
