#!/bin/bash
# Download Google's NQ Parquet files from Hugging Face (~57 GB) and convert them to the simplified format.
# Uses CPUs and network only; ~1-2 h. Then submit d4_nq_build.sbatch.
#SBATCH --job-name=d4_nq_download
# GPU account: change here, or override at submit time with  sbatch --account=<acct> ...
#SBATCH --account=eee6778
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/d4_env.sh
WORKERS=8 DEST=$NQ_DIR bash scripts/download_nq.sh
