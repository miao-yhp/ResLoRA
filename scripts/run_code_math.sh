#!/usr/bin/env bash
set -euo pipefail

# Hugging Face preset used in the Code and Math experiments.
RESLORA_MODEL_ID="${RESLORA_MODEL_ID:-meta-llama/Llama-2-7b-chat-hf}"
RESLORA_DATASET_ID="${RESLORA_DATASET_ID:?Set RESLORA_DATASET_ID to the instruction dataset path or Hugging Face dataset ID.}"
RESLORA_TASK="${RESLORA_TASK:-python}"
RESLORA_OUTPUT_DIR="${RESLORA_OUTPUT_DIR:-outputs/${RESLORA_TASK}-reslora}"
RESLORA_SEED="${RESLORA_SEED:-42}"
RESLORA_RANK="${RESLORA_RANK:-8}"
RESLORA_ALPHA="${RESLORA_ALPHA:-8}"
RESLORA_MODE="${RESLORA_MODE:-BI+IA}"
RESLORA_PROJECTION_INIT="${RESLORA_PROJECTION_INIT:-identity}"
RESLORA_PROJECTION_SCALE="${RESLORA_PROJECTION_SCALE:-1.0}"
RESLORA_DEEPSPEED="${RESLORA_DEEPSPEED:-deepspeed}"

case "$RESLORA_TASK" in
  metamath)
    RESLORA_SUB_TASK="${RESLORA_SUB_TASK:-metamath:100000}"
    RESLORA_GRADIENT_ACCUMULATION="${RESLORA_GRADIENT_ACCUMULATION:-4}"
    ;;
  python)
    RESLORA_SUB_TASK="${RESLORA_SUB_TASK:-python:104848}"
    RESLORA_GRADIENT_ACCUMULATION="${RESLORA_GRADIENT_ACCUMULATION:-16}"
    ;;
  *)
    echo "RESLORA_TASK must be metamath or python" >&2
    exit 2
    ;;
esac

"$RESLORA_DEEPSPEED" reslora/training/train_causal_lm.py \
  --model_name_or_path "$RESLORA_MODEL_ID" \
  --full_finetune False \
  --use_reslora True \
  --reslora_mode "$RESLORA_MODE" \
  --projection_init "$RESLORA_PROJECTION_INIT" \
  --projection_scale "$RESLORA_PROJECTION_SCALE" \
  --target_modules q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj \
  --lora_rank "$RESLORA_RANK" \
  --lora_alpha "$RESLORA_ALPHA" \
  --lora_dropout 0 \
  --init_weights True \
  --data_path "$RESLORA_DATASET_ID" \
  --sub_task "$RESLORA_SUB_TASK" \
  --dataset_split train \
  --dataset_field instruction output \
  --output_dir "$RESLORA_OUTPUT_DIR" \
  --num_train_epochs 1 \
  --model_max_length 512 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps "$RESLORA_GRADIENT_ACCUMULATION" \
  --learning_rate 2e-5 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --report_to none \
  --seed "$RESLORA_SEED"
