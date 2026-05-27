#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUT_DIR="${1:-outputs/bimark}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-100}"
MESSAGE="${MESSAGE:-01011010}"

rm -rf "$OUT_DIR"
python method/run_generation.py \
  --method bimark \
  --model "$MODEL_PATH" \
  --output-dir "$OUT_DIR" \
  --num-prompts "$NUM_PROMPTS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --message "$MESSAGE" \
  --delta "${BIMARK_DELTA:-1.0}" \
  --partition-seeds "${BIMARK_PARTITION_SEEDS:-0,1,2,3,4,5,6,7,8,9}" \
  --top-k 50 \
  --temperature 1.0
