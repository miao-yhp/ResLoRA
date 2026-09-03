#!/usr/bin/env bash
set -euo pipefail

# Hugging Face preset used in the GLUE experiments.
RESLORA_MODEL_ID="${RESLORA_MODEL_ID:-microsoft/deberta-v3-base}"
RESLORA_TASK="${RESLORA_TASK:-cola}"
RESLORA_METHOD="${RESLORA_METHOD:-reslora_full}"
RESLORA_OUTPUT_DIR="${RESLORA_OUTPUT_DIR:-outputs/glue-${RESLORA_TASK}-${RESLORA_METHOD}}"
RESLORA_SEED="${RESLORA_SEED:-42}"
RESLORA_RANK="${RESLORA_RANK:-8}"
RESLORA_ALPHA="${RESLORA_ALPHA:-8}"
RESLORA_PROJECTION_INIT="${RESLORA_PROJECTION_INIT:-identity}"
RESLORA_PROJECTION_SCALE="${RESLORA_PROJECTION_SCALE:-1.0}"
RESLORA_PYTHON="${RESLORA_PYTHON:-python3}"

"$RESLORA_PYTHON" -m reslora.glue.train_glue \
  --model_name_or_path "$RESLORA_MODEL_ID" \
  --task "$RESLORA_TASK" \
  --method "$RESLORA_METHOD" \
  --seed "$RESLORA_SEED" \
  --rank "$RESLORA_RANK" \
  --alpha "$RESLORA_ALPHA" \
  --projection_init "$RESLORA_PROJECTION_INIT" \
  --projection_scale "$RESLORA_PROJECTION_SCALE" \
  --output_dir "$RESLORA_OUTPUT_DIR"
