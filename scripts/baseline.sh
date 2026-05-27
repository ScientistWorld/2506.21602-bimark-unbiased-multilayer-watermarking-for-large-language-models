#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <output-dir> <mpac-logit-delta>

set -e

cd /home/user

OUT_DIR="${1:-outputs/mpac_1}"
MPAC_LOGIT_DELTA="${2:-1.0}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-100}"
MESSAGE="${MESSAGE:-01011010}"

rm -rf "$OUT_DIR"
python method/run_generation.py \
  --method mpac \
  --model "$MODEL_PATH" \
  --output-dir "$OUT_DIR" \
  --num-prompts "$NUM_PROMPTS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --message "$MESSAGE" \
  --mpac-logit-delta "$MPAC_LOGIT_DELTA" \
  --partition-seeds 11 \
  --top-k 50 \
  --temperature 1.0
