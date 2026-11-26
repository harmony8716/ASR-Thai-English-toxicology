#!/usr/bin/env bash
set -euo pipefail
python=$1
entry=$2
shift 2
: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
: "${MODEL_ROOT:?Set MODEL_ROOT to the pretrained models directory}"
unset PYTHONHOME PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

run="${entry%.py}_${SLURM_JOB_ID:?}_${SLURM_RESTART_COUNT:-0}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run="${SLURM_ARRAY_JOB_ID:?}_${SLURM_ARRAY_TASK_ID}_${SLURM_RESTART_COUNT:-0}"
fi

# One Slurm task launches one training process per GPU.
exec srun --ntasks=1 --gpu-bind=none "$python" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=2 "$entry" "$@" \
    --data "$DATA_ROOT" --models "$MODEL_ROOT" --output "${OUTPUT_ROOT:-results}/$run"
