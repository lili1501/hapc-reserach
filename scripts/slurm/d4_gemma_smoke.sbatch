#!/bin/bash
# Gemma-3-12B SMOKE TEST (about 30-60 min): 2 NQ pages and 26 RULER-4K examples with every method of the main
# runs, to catch errors or out-of-memory before the full array. Output goes to results/d4/smoke_gemma12b_*.
#SBATCH --job-name=d4_gemma_smoke
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
export MODEL_NAME=gemma-3-12b-it
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
HEADS=results/heads/${MODEL_NAME}_retrieval.npy
HK=(); [ -f "$HEADS" ] && HK=(--head-scores "$HEADS")
COMMON=(--model "$MODEL" --hf-name "$HF_NAME" --params "$PARAMS" --allocation hapc --alloc-beta 0.25 --alloc-n0 5
        --alloc-mode mass --pseudo-history generic --history-methods hapc alloc_only tokens_only --log-shares
        --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0 "${HK[@]}" --taskpress --beyondrag)
rm -rf results/d4/smoke_gemma12b_nq results/d4/smoke_gemma12b_ruler4k
python scripts/run_experiment.py "${COMMON[@]}" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
    --split eval --n-docs 2 --n-future 20 --checkpoints 0 5 10 \
    --agnostic kvzip expected_attention adakv_expected_attention compactor snapkv_context_end \
    --out results/d4/smoke_gemma12b_nq
python scripts/run_experiment.py "${COMMON[@]}" --dataset ruler --ruler-len 4096 --ruler-per-task 2 \
    --n-docs 1000 --n-future 1 --checkpoints 0 5 \
    --agnostic kvzip expected_attention adakv_expected_attention criticalkv_ada snapkv_context_end \
               streaming_llm keydiff knorm tova compactor kvzap duo_attention \
    --out results/d4/smoke_gemma12b_ruler4k
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
