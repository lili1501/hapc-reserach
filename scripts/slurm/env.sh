# Shared setup for all HAPC research jobs: lab storage (parisa.rashidi), caches in /blue, not $HOME.
export BLUE=/blue/parisa.rashidi/spriyadarshani
export PYTHONNOUSERSITE=True
export HF_HOME=$BLUE/cache/huggingface PIP_CACHE_DIR=$BLUE/cache/pip TORCH_HOME=$BLUE/cache/torch
export XDG_CACHE_HOME=$BLUE/cache/xdg TRITON_CACHE_DIR=$BLUE/cache/triton MPLCONFIGDIR=$BLUE/cache/matplotlib
module load conda
conda activate $BLUE/conda_envs/hapc
cd $BLUE/HAPC_KVCache/hapc-reserach
export MODEL=${MODEL:-/orange/parisa.rashidi/spriyadarshani/models/llama32_3b_instruct}
nvidia-smi --query-gpu=name,memory.total --format=csv
