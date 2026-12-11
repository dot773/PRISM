#!/usr/bin/env bash
# Evaluate a source-trained checkpoint with the paper's inference configuration:
# B = 8, seed 1029, tau = 0.65, V = 4, k = 2, N_step = 3, lr 5e-7, lambda_m = 0.5.
# The script first reports the checkpoint without adaptation, then with TT-FA.
# With the default FAA checkpoint these are "FAA only" and the full PRISM;
# with USE_FAA=0 and a baseline checkpoint they are "Baseline" and "TT-FA only".
set -euo pipefail

# USE_FAA=0 gives the probabilistic prompt-flow baseline of the component
# study (Fig. 3); it differs from the default run only in FAA.
FAA_ARGS=()
if [[ "${USE_FAA:-1}" == "1" ]]; then
  FAA_ARGS+=(--use_faa)
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 CHECKPOINT DATASET [additional test_tta.py arguments]" >&2
  exit 2
fi

CHECKPOINT="$1"
DATASET="$2"
shift 2

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

EXTRA_ARGS=()
if [[ "${DATASET}" == "drct_full" ]]; then
  # DRCT-19: 16 generation/DR conditions + 3 inpainting conditions.
  : "${COCO_VAL_ROOT:?set COCO_VAL_ROOT to the MSCOCO val2017 directory}"
  EXTRA_ARGS+=(--include_supplemental --coco_val_root "${COCO_VAL_ROOT}")
fi

python test_tta.py \
  --dataset "${DATASET}" \
  --ckpt_path "${CHECKPOINT}" \
  --gpu "${GPU_IDS:-0}" \
  --eval_batch_size 8 \
  --seed 1029 \
  --num_workers "${NUM_WORKERS:-8}" \
  ${FAA_ARGS[@]+"${FAA_ARGS[@]}"} \
  --use_tta \
  --confidence_threshold 0.65 \
  --num_views 4 \
  --num_selected_views 2 \
  --tta_steps 3 \
  --tta_lr 5e-7 \
  --lambda_marg 0.5 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  "$@"
