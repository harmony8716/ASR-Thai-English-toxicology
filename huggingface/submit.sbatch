#!/usr/bin/env bash
#SBATCH --job-name=asr-hf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6-00:00:00
#SBATCH --array=0-5%1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -d huggingface ]]; then cd huggingface; fi
exec bash ../launch.sh "${HF_PYTHON:-python}" train.py --index "${SLURM_ARRAY_TASK_ID:?}"
