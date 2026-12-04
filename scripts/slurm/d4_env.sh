# Shared settings for all d4_*.sbatch jobs. Edit paths HERE only.
# Sourced by each job:  source scripts/slurm/d4_env.sh
# Choose a model with MODEL_NAME (folder name), e.g.  MODEL_NAME=Llama-3.1-8B-Instruct source scripts/slurm/d4_env.sh
export BLUE_DIR=/blue/parisa.rashidi/spriyadarshani
export ORANGE_DIR=/orange/parisa.rashidi/spriyadarshani
export HAPC_ENV=$BLUE_DIR/conda_envs/hapc
export NQ_DIR=$BLUE_DIR/data/nq
export HF_HOME=${HF_HOME:-$BLUE_DIR/.cache/huggingface}
export TQDM_MININTERVAL=30 HF_HUB_DISABLE_PROGRESS_BARS=1
export PARAMS=results/d3/tune_acc/selected_params_all.json   # tuned HAPC + KVzip-prior setting from D3

module load conda
conda activate "$HAPC_ENV"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

# Hugging Face login token (needed for gated models / KVzap weights): use wherever `hf auth login` saved it.
for t in "$HF_HOME/token" "$HOME/.cache/huggingface/token" "$ORANGE_DIR/.cache/huggingface/token" "$BLUE_DIR/.cache/huggingface/token"; do
  if [ -f "$t" ]; then export HF_TOKEN_PATH=$t; break; fi
done

# Model: first folder named $MODEL_NAME found in these places. Always recomputed (sbatch copies your shell's
# variables into the job, so an old MODEL must not leak in); set MODEL_OVERRIDE=<path> to force a path.
MODEL_NAME=${MODEL_NAME:-Llama-3.2-3B-Instruct}
MODEL=${MODEL_OVERRIDE:-}
if [ -z "$MODEL" ]; then
  for d in $BLUE_DIR/models $ORANGE_DIR/models /blue/eee6778/spriyadarshani/models; do
    if [ -d "$d/$MODEL_NAME" ]; then MODEL=$d/$MODEL_NAME; break; fi
  done
fi
if [ -z "${MODEL:-}" ]; then
  echo "ERROR: no folder $MODEL_NAME in $BLUE_DIR/models, $ORANGE_DIR/models or /blue/eee6778/spriyadarshani/models"
  return 1 2>/dev/null || exit 1
fi
export MODEL
case "$MODEL_NAME" in   # Hugging Face id, so KVzap / DuoAttention can find their per-model weights
  Llama-3.2-3B-Instruct) HF_NAME=meta-llama/Llama-3.2-3B-Instruct ;;
  Llama-3.1-8B-Instruct|Meta-Llama-3.1-8B-Instruct) HF_NAME=meta-llama/Llama-3.1-8B-Instruct ;;
  Mistral-7B-Instruct-v0.3) HF_NAME=mistralai/Mistral-7B-Instruct-v0.3 ;;
  Mistral-Nemo-Instruct-2407) HF_NAME=mistralai/Mistral-Nemo-Instruct-2407 ;;
  gemma-3-12b-it) HF_NAME=google/gemma-3-12b-it ;;
  *) HF_NAME=${HF_NAME:-} ;;
esac
export HF_NAME
mkdir -p "$NQ_DIR" "$HF_HOME" logs
echo "host=$(hostname) env=$HAPC_ENV MODEL=$MODEL HF_NAME=$HF_NAME token=${HF_TOKEN_PATH:-none} NQ_DIR=$NQ_DIR"
