#!/usr/bin/env bash
#SBATCH --job-name=typhoon-asr-streaming-nemotron-0.6b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -d nemo ]]; then cd nemo; fi
exec bash ../launch.sh "${NEMO_PYTHON:-python}" train_typhoon_asr_streaming_nemotron_0_6b.py
