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
# Estimated total download size: 3.1 GB (model 3.1 GB + C4 shard 15 MB)
# Estimated disk usage after extraction: 3.1 GB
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

# C4 RealNewsLike validation shard: source of the public train prompts
# (data/build_train_prompts.py) and of the hidden test prompts
# (eval/test/build_prompts.py).  Both prompt files are tracked in git; the
# shard is only needed to rebuild them.
C4_DIR="data/downloads/c4"
C4_FILE="$C4_DIR/c4-realnewslike-validation.00000-of-00001.json.gz"
mkdir -p "$C4_DIR"
if [ ! -s "$C4_FILE" ]; then
  curl -L --fail --retry 5 \
    "https://huggingface.co/datasets/allenai/c4/resolve/main/realnewslike/c4-validation.00000-of-00001.json.gz" \
    -o "$C4_FILE.partial"
  mv "$C4_FILE.partial" "$C4_FILE"
fi
