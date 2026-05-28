#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 3 GB
# Estimated disk usage after extraction: 3 GB
#
# This script writes to workspace-local paths so a fresh clone can be
# prepared without any machine-specific cache assumptions.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

HF_REPO="Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DIR="data/downloads/Qwen2.5-1.5B-Instruct"
MODEL_FILES=(
  LICENSE
  README.md
  config.json
  generation_config.json
  merges.txt
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.json
)

mkdir -p "$MODEL_DIR"

if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$HF_REPO" \
    --local-dir "$MODEL_DIR" \
    --local-dir-use-symlinks False \
    --include "${MODEL_FILES[@]}"
else
  for file in "${MODEL_FILES[@]}"; do
    if [ ! -f "$MODEL_DIR/$file" ]; then
      curl -L --fail --retry 5 --continue-at - \
        "https://huggingface.co/$HF_REPO/resolve/main/$file" \
        -o "$MODEL_DIR/$file"
    fi
  done
fi
