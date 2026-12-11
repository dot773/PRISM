#!/usr/bin/env bash
# Paper configuration: 4 GPUs x 48 images x 2 accumulation steps (384 images
# per update), Adam, constant lr 4e-4, 3 epochs; the last epoch is released.
set -euo pipefail

# USE_FAA=0 gives the probabilistic prompt-flow baseline of the component
# study (Fig. 3); it differs from the default run only in FAA.
FAA_ARGS=()
if [[ "${USE_FAA:-1}" == "1" ]]; then
  FAA_ARGS+=(--use_faa)
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

DATASET="${1:-genimage}"

mkdir -p checkpoints logs runs

torchrun \
  --nproc_per_node=4 \
  --master_port="${MASTER_PORT:-29500}" \
  main_ddp.py \
  --dataset "${DATASET}" \
  --backbone "ViT-L/14" \
  --batch_size 48 \
  --accumulation_steps 2 \
  --epochs 3 \
  --optim_type Adam \
  --lr 4e-4 \
  --seed 1029 \
  --gpu 0 \
  --lora_position half-up \
  --lora_r 4 \
  --lora_alpha 0.5 \
  --lora_params qkv \
  --num_flows 10 \
  --sample_num 10 \
  --prompt_num 2 \
  --prompt_share_len 3 \
  --prompt_private_len 7 \
  --prompt_class_len 10 \
  --num_select_rate 0.5 \
  --lambda_rec 0.5 \
  --lambda_kl 0.001 \
  --lambda_contra 0.5 \
  --lambda_ort 1.0 \
  --num_workers "${NUM_WORKERS:-8}" \
  ${FAA_ARGS[@]+"${FAA_ARGS[@]}"}
