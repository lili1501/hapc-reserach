#!/bin/bash
# WEEK 2 DIAGNOSIS: why probes give ~0 on Llama-3.1-8B NQ but +13-19 on Llama-3.2-3B and Mistral-7B.
# Nothing here changes the pre-specified main results; these runs explain them.
#   tasks 0-5 : headroom check, every model x dataset (eval docs, same settings as week 1/2):
#               KVzip, probes N=5, and the evidence / attention oracles under KVzip's OWN per-head budgets
#               (--oracle-alloc), plus evidence retention per mask (--diagnose).
#               model = i / 2 (3B, 8B, Mistral), dataset = i % 2 (0 NQ, 1 SQuAD)
#   tasks 6-9 : beta sensitivity on Llama-3.1-8B, NQ TUNING pages only (never the eval pages):
#               beta 0.1 | 0.25 | 0.5 | 1.0, generic probes N = 5, 10
#   task 10   : Llama-3.1-8B NQ eval with REAL past questions instead of probes (original HAPC-Alloc)
#SBATCH --job-name=d4_week2_diag
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --array=0-10%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
i=$SLURM_ARRAY_TASK_ID
MODELS=(Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct Mistral-7B-Instruct-v0.3); TAGS=(llama3b llama8b mistral7b)
if [ "$i" -lt 6 ]; then m=$((i / 2)); else m=1; fi
export MODEL_NAME=${MODELS[$m]}; MTAG=${TAGS[$m]}
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
LIMIT=(); [ "$MTAG" = mistral7b ] && LIMIT=(--max-context-tokens 30000)
NQ=(--dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl")
BASE=(--model "$MODEL" --hf-name "$HF_NAME" --allocation hapc --alloc-n0 5 --alloc-mode mass --params "$PARAMS"
      --no-oracles --keeps 0.1 0.2 0.3 --stream shuffled --stream-seed 0 --agnostic kvzip "${LIMIT[@]}")

if [ "$i" -lt 6 ]; then
  if [ $((i % 2)) -eq 0 ]; then DS=("${NQ[@]}" --split eval --n-docs 42 --n-future 20); DTAG=nq
  else DS=(--dataset squad --split eval --n-docs 50 --n-future 60); DTAG=squad; fi
  python scripts/run_experiment.py "${BASE[@]}" "${DS[@]}" --alloc-beta 0.25 --pseudo-history generic \
      --checkpoints 0 5 --history-methods hapc --oracle-alloc --diagnose \
      --out "results/d4/week2_diag_${MTAG}_${DTAG}"
elif [ "$i" -lt 10 ]; then
  BETAS=(0.1 0.25 0.5 1.0); B=${BETAS[$((i - 6))]}
  python scripts/run_experiment.py "${BASE[@]}" "${NQ[@]}" --split tune --n-docs 10 --n-future 20 \
      --alloc-beta "$B" --pseudo-history generic --checkpoints 0 5 10 --history-methods hapc \
      --out "results/d4/week2_beta_llama8b/mass_b${B}"
else
  python scripts/run_experiment.py "${BASE[@]}" "${NQ[@]}" --split eval --n-docs 42 --n-future 20 \
      --alloc-beta 0.25 --checkpoints 0 5 10 --history-methods hapc alloc_only \
      --out "results/d4/week2_realhist_llama8b_nq"
fi
