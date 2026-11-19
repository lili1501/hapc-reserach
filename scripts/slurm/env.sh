# Shared setup for all HAPC jobs: environment and caches in /blue, not $HOME.
export BLUE=/blue/eee6778/spriyadarshani
export PYTHONNOUSERSITE=True
export HF_HOME=$BLUE/cache/huggingface PIP_CACHE_DIR=$BLUE/cache/pip TORCH_HOME=$BLUE/cache/torch
export XDG_CACHE_HOME=$BLUE/cache/xdg TRITON_CACHE_DIR=$BLUE/cache/triton MPLCONFIGDIR=$BLUE/cache/matplotlib
module load conda
conda activate $BLUE/conda/envs/hapc
cd $BLUE/Final_Project_lili1501
export MODEL=${MODEL:-$BLUE/models/Llama-3.2-3B-Instruct}
nvidia-smi --query-gpu=name,memory.total --format=csv
