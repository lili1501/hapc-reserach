#!/bin/bash
# 20-minute check of the final pipeline on Llama-3.2-3B: retrieval heads (small), then 1 SQuAD tuning doc
# and 3 RULER-4K examples with HeadKV + TaskPress + probes. Look for errors and [skip] lines in the log.
#SBATCH --job-name=d4_final_smoke
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
export MODEL_NAME=Llama-3.2-3B-Instruct
source scripts/slurm/d4_env.sh
python scripts/build_retrieval_heads.py --model "$MODEL" --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
    --lengths 4000 --depths 0.5 --needles 2 --out results/heads_smoke
H=results/heads_smoke/${MODEL_NAME}_retrieval.npy
C=(--model "$MODEL" --params "$PARAMS" --allocation hapc --alloc-beta 0.25 --alloc-n0 5 --alloc-mode mass
   --pseudo-history generic --history-methods hapc --log-shares --no-oracles --keeps 0.2 --head-scores "$H" --taskpress --beyondrag)
python scripts/run_experiment.py "${C[@]}" --dataset squad --split tune --n-docs 1 --n-future 10 --checkpoints 0 5 \
    --stream shuffled --agnostic kvzip --out results/d4/final_smoke_squad
python scripts/run_experiment.py "${C[@]}" --dataset ruler --ruler-len 4096 --ruler-per-task 1 --n-docs 3 --n-future 1 \
    --checkpoints 0 5 --stream shuffled --agnostic kvzip expected_attention --out results/d4/final_smoke_ruler
python scripts/week1_summary.py --runs "results/d4/final_smoke_*/*"
python scripts/head_analysis.py --runs "results/d4/final_smoke_squad/*" --retrieval "$H"
