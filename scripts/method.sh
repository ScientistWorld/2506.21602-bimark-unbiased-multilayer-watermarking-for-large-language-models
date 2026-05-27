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
  --delta "${BIMARK_DELTA:-0.2}" \
  --partition-seeds "${BIMARK_PARTITION_SEEDS:-11,23,37,41,53,67,79,83,97,101,103,107,109,113,127,131,137,139,149,151}" \
  --top-k 50 \
  --temperature 1.0
