#!/bin/bash
# Gemma-3-12B: every experiment the other four models have, with identical settings (5 generic probes, beta 0.25,
# n0 5, mass; nothing retuned). Only Gemma's full-attention layers are scored and compressed; its sliding-window
# layers are left untouched (as in the KVzip paper's code and KVPress). Output folders use the tag gemma12b.
#   tasks  0-3 : final runs (as d4_final)           NQ, SQuAD, RULER-4K, RULER-16K      needs d4_gemma_heads
#                NQ/SQuAD also hold the main-table baselines (for other models these came from the week-2 runs)
#   tasks  4-7 : second base, AdaKV-EA (as d4_second_base)   NQ, SQuAD, RULER-4K, RULER-16K
#   tasks 8-11 : decomposition (as d4_decomp)       KVzip NQ, KVzip R16K, AdaKV NQ, AdaKV R16K
#   task 12-13 : equal per-head budgets (as d4_kvzip_uniform)   NQ, SQuAD
#   task 14-15 : parametric-memory control (as d4_leak)         NQ, SQuAD
#SBATCH --job-name=d4_gemma
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=48:00:00
#SBATCH --array=0-15%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
export MODEL_NAME=gemma-3-12b-it; MTAG=gemma12b
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
NQ=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" --split eval --n-docs 42 --n-future 20 --checkpoints 0 5 10)
SQ=(--dataset squad --split eval --n-docs 50 --n-future 60 --checkpoints 0 5 10)
R4=(--dataset ruler --ruler-len 4096 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5)
R16=(--dataset ruler --ruler-len 16384 --ruler-per-task 20 --n-docs 1000 --n-future 1 --checkpoints 0 5)
PROBES=(--params "$PARAMS" --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass --pseudo-history generic
        --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0)
ALL_BASELINES=(kvzip expected_attention adakv_expected_attention criticalkv_ada snapkv_context_end
               pyramidkv_context_end streaming_llm keydiff knorm tova compactor kvzap duo_attention)
MAIN_BASELINES=(kvzip expected_attention adakv_expected_attention compactor snapkv_context_end)
run() { python scripts/run_experiment.py --model "$MODEL" --hf-name "$HF_NAME" "$@"; }

if [ "$i" -le 3 ]; then
  HEADS=results/heads/${MODEL_NAME}_retrieval.npy
  [ -f "$HEADS" ] || { echo "missing $HEADS - run d4_gemma_heads first"; exit 1; }
  F=("${PROBES[@]}" --history-methods hapc alloc_only --log-shares --head-scores "$HEADS" --taskpress --beyondrag)
  case $i in
    0) run "${F[@]}" "${NQ[@]}" --agnostic "${MAIN_BASELINES[@]}" --out results/d4/final_${MTAG}_nq ;;
    1) run "${F[@]}" "${SQ[@]}" --agnostic "${MAIN_BASELINES[@]}" --out results/d4/final_${MTAG}_squad ;;
    2) run "${F[@]}" "${R4[@]}" --agnostic "${ALL_BASELINES[@]}" --out results/d4/final_${MTAG}_ruler4k ;;
    3) run "${F[@]}" "${R16[@]}" --agnostic "${ALL_BASELINES[@]}" --out results/d4/final_${MTAG}_ruler16k ;;
  esac
elif [ "$i" -le 7 ]; then
  A=("${PROBES[@]}" --prior expected_attention --prior-alloc adakv --history-methods hapc alloc_only --log-shares
     --agnostic adakv_expected_attention expected_attention kvzip)
  DSETS=(NQ SQ R4 R16); TAGS=(nq squad ruler4k ruler16k); k=$((i - 4))
  declare -n D=${DSETS[$k]}
  run "${A[@]}" "${D[@]}" --out results/d4/adakv_${MTAG}_${TAGS[$k]}
elif [ "$i" -le 11 ]; then
  k=$((i - 8))
  if [ $((k / 2)) -eq 0 ]; then BASE=(--prior kvzip --prior-alloc global); BTAG=kvzip
  else BASE=(--prior expected_attention --prior-alloc adakv); BTAG=adakv; fi
  if [ $((k % 2)) -eq 0 ]; then DS=("${NQ[@]}"); DTAG=nq; else DS=("${R16[@]}"); DTAG=ruler16k; fi
  run "${PROBES[@]}" "${BASE[@]}" --history-methods hapc alloc_only tokens_only --agnostic "${DS[@]}" \
      --out results/d4/decomp_${BTAG}_${MTAG}_${DTAG}
elif [ "$i" -le 13 ]; then
  if [ "$i" -eq 12 ]; then DS=("${NQ[@]}"); DTAG=nq; else DS=("${SQ[@]}"); DTAG=squad; fi
  python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" --params "$PARAMS" --allocation uniform \
      --pseudo-history generic --history-methods hapc --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled \
      --stream-seed 0 --agnostic kvzip --out results/d4/kvzip_uniform_${MTAG}_${DTAG}
else
  if [ "$i" -eq 14 ]; then DS=("${NQ[@]}"); DTAG=nq; else DS=("${SQ[@]}"); DTAG=squad; fi
  python scripts/run_experiment.py --model "$MODEL" "${DS[@]}" --stream shuffled --stream-seed 0 \
      --prior expected_attention --agnostic --history-methods --no-oracles --leak-control \
      --out results/d4/leak_${MTAG}_${DTAG}
fi
