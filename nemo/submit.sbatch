#!/usr/bin/env bash
#SBATCH --job-name=asr-nemo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6-00:00:00
#SBATCH --array=0-2%1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -d nemo ]]; then cd nemo; fi
exec bash ../launch.sh "${NEMO_PYTHON:-python}" train.py --index "${SLURM_ARRAY_TASK_ID:?}"
