#!/bin/bash
# Generate the unwatermarked control for the clean extraction benchmark.

set -e

cd /home/user

OUT_DIR="${1:-outputs/no_watermark}"

python method/run_generation.py \
  --method no_watermark \
  --output-dir "$OUT_DIR" \
  --num-prompts "${NUM_PROMPTS:-8}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-100}" \
  --model "${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}" \
  --prompts "${PROMPTS_PATH:-data/prompts/news_prompts.jsonl}" \
  --message "${MESSAGE:-01011010}" \
  --random-message \
  --seed "${SEED:-1234}"
