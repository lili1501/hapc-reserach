#!/bin/bash
# Key figure: gain over KVzip vs repeat rate (paraphrase repeats only, controlled stream).
# Tasks 0-3: SQuAD (50 eval docs, N=20, 20 future); tasks 4-7: NQ (42 eval pages, N=20, 10 future).
# Documents that cannot reach a rate are listed in <out>/skipped.txt (report the counts).
#SBATCH --job-name=d4_repeat_sweep
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=16:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
[ -f "$PARAMS" ] || { echo "missing $PARAMS"; exit 1; }
RATES=(0.0 0.1 0.25 0.5)
i=$SLURM_ARRAY_TASK_ID
R=${RATES[$((i % 4))]}
if [ "$i" -lt 4 ]; then
  python scripts/run_experiment.py --model "$MODEL" --dataset squad --split eval --n-docs 50 \
      --stream controlled --repeat-rate "$R" --n-future 20 --checkpoints 0 20 --keeps 0.1 0.2 \
      --params "$PARAMS" --agnostic kvzip --history-methods hapc --no-oracles --out results/d4/repeat_sweep
else
  python scripts/run_experiment.py --model "$MODEL" --dataset nq --nq-docs "$NQ_DIR/nq_docs_relaxed_q30.jsonl" \
      --split eval --n-docs 42 --stream controlled --repeat-rate "$R" --n-future 10 --checkpoints 0 20 \
      --keeps 0.1 0.2 --params "$PARAMS" --agnostic kvzip --history-methods hapc --no-oracles \
      --out results/d4/repeat_sweep
fi
