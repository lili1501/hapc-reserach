#!/bin/bash
# FINAL RUNS: the two missing baselines on every model, plus RULER as a third benchmark.
# Each run has, on the same documents: KVzip, probes N=5 (main method; hapc + alloc_only), HeadKV
# (retrieval-head budgets + KVzip tokens; pools 0.2 / 0.5 / 0.8), TaskPress-style (task guide x value
# outliers) and Beyond-RAG (task prompt +/- few-shot QA picks tokens). RULER runs add all other KVPress baselines. --log-shares feeds scripts/head_analysis.py.
# task i: model = i / 4 (3B, 8B, Mistral-7B, NeMo-12B); dataset = i % 4 (NQ, SQuAD, RULER-4K, RULER-16K)
# Submit AFTER d4_heads (needs results/heads/<model>_retrieval.npy).
#SBATCH --job-name=d4_final
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=36:00:00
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
HEADS=results/heads/${MODEL_NAME}_retrieval.npy
[ -f "$HEADS" ] || { echo "missing $HEADS - run d4_heads first"; exit 1; }
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --params "$PARAMS" --allocation hapc --alloc-beta 0.25 --alloc-n0 5
        --alloc-mode mass --pseudo-history generic --history-methods hapc alloc_only --log-shares --no-oracles
        --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0 --head-scores "$HEADS" --taskpress --beyondrag)
ALL_BASELINES=(kvzip expected_attention adakv_expected_attention criticalkv_ada snapkv_context_end
               pyramidkv_context_end streaming_llm keydiff knorm tova compactor kvzap duo_attention)
case $((i % 4)) in
  0) LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
     DS=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20
         --checkpoints 0 5 10 --agnostic kvzip "${LIMIT[@]}"); DTAG=nq ;;
  1) DS=(--dataset squad --split eval --n-docs 50 --n-future 60 --checkpoints 0 5 10 --agnostic kvzip); DTAG=squad ;;
  2) DS=(--dataset ruler --ruler-len 4096 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5
         --agnostic "${ALL_BASELINES[@]}"); DTAG=ruler4k ;;
  3) DS=(--dataset ruler --ruler-len 16384 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5
         --agnostic "${ALL_BASELINES[@]}"); DTAG=ruler16k ;;
esac
python scripts/run_experiment.py "${COMMON[@]}" "${DS[@]}" --out "results/d4/final_${MTAG}_${DTAG}"
