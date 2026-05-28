#!/bin/bash
# Resume the corrected clean-extraction rerun after the previous job timed out.

set -e

cd /home/user

export TOKENIZERS_PARALLELISM=false
export NUM_PROMPTS="${NUM_PROMPTS:-24}"
export MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"

echo "[resume] Regenerating the interrupted 16-bit BiMark 300-token artifact"
MESSAGE="0101101010010110" MAX_NEW_TOKENS=300 \
  bash scripts/method.sh "outputs/bimark_16bit_len300"

echo "[resume] Regenerating all 32-bit artifacts after the MPAC baseline fix"
MESSAGE="01011010100101100110100110100101"
for LEN in 50 100 200 300; do
  echo "[resume] 32-bit length ${LEN}: no watermark"
  MAX_NEW_TOKENS="$LEN" bash scripts/no_watermark.sh "outputs/no_watermark_32bit_len${LEN}"

  echo "[resume] 32-bit length ${LEN}: MPAC delta 1.0"
  MAX_NEW_TOKENS="$LEN" bash scripts/baseline.sh "outputs/mpac_1_32bit_len${LEN}" 1.0

  echo "[resume] 32-bit length ${LEN}: MPAC delta 1.5"
  MAX_NEW_TOKENS="$LEN" bash scripts/baseline.sh "outputs/mpac_1_5_32bit_len${LEN}" 1.5

  echo "[resume] 32-bit length ${LEN}: BiMark"
  MAX_NEW_TOKENS="$LEN" bash scripts/method.sh "outputs/bimark_32bit_len${LEN}"
done

echo "[resume] Evaluating corrected active clean-extraction grid"
bash scripts/evaluate.sh \
  outputs/mpac_1_8bit_len50 outputs/mpac_1_5_8bit_len50 outputs/bimark_8bit_len50 \
  outputs/mpac_1_8bit_len100 outputs/mpac_1_5_8bit_len100 outputs/bimark_8bit_len100 \
  outputs/mpac_1_8bit_len200 outputs/mpac_1_5_8bit_len200 outputs/bimark_8bit_len200 \
  outputs/mpac_1_8bit_len300 outputs/mpac_1_5_8bit_len300 outputs/bimark_8bit_len300 \
  outputs/mpac_1_16bit_len50 outputs/mpac_1_5_16bit_len50 outputs/bimark_16bit_len50 \
  outputs/mpac_1_16bit_len100 outputs/mpac_1_5_16bit_len100 outputs/bimark_16bit_len100 \
  outputs/mpac_1_16bit_len200 outputs/mpac_1_5_16bit_len200 outputs/bimark_16bit_len200 \
  outputs/mpac_1_16bit_len300 outputs/mpac_1_5_16bit_len300 outputs/bimark_16bit_len300 \
  outputs/mpac_1_32bit_len50 outputs/mpac_1_5_32bit_len50 outputs/bimark_32bit_len50 \
  outputs/mpac_1_32bit_len100 outputs/mpac_1_5_32bit_len100 outputs/bimark_32bit_len100 \
  outputs/mpac_1_32bit_len200 outputs/mpac_1_5_32bit_len200 outputs/bimark_32bit_len200 \
  outputs/mpac_1_32bit_len300 outputs/mpac_1_5_32bit_len300 outputs/bimark_32bit_len300 \
  --compute-ppl

python eval/bimark_evaluator.py \
  outputs/no_watermark_8bit_len50 outputs/no_watermark_8bit_len100 outputs/no_watermark_8bit_len200 outputs/no_watermark_8bit_len300 \
  outputs/no_watermark_16bit_len50 outputs/no_watermark_16bit_len100 outputs/no_watermark_16bit_len200 outputs/no_watermark_16bit_len300 \
  outputs/no_watermark_32bit_len50 outputs/no_watermark_32bit_len100 outputs/no_watermark_32bit_len200 outputs/no_watermark_32bit_len300 \
  --compute-ppl --output scoring/control_scores.json --details scoring/control_eval_details.json

python validate.py --compare
