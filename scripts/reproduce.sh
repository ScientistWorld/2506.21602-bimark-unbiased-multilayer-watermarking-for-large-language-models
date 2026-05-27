#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

LENGTHS="${LENGTHS:-${MAX_NEW_TOKENS:-100}}"
GENERATE_LENGTHS="${GENERATE_LENGTHS:-$LENGTHS}"
EVAL_LENGTHS="${EVAL_LENGTHS:-$GENERATE_LENGTHS}"
MESSAGE_SPECS="${MESSAGE_SPECS:-8:01011010}"
INPUT_DIRS=()
CONTROL_DIRS=()

for SPEC in $MESSAGE_SPECS; do
  BIT_LABEL="${SPEC%%:*}"
  MESSAGE="${SPEC#*:}"
  if [ "$BIT_LABEL" = "$SPEC" ]; then
    BIT_LABEL="${#MESSAGE}"
  fi

  for LEN in $GENERATE_LENGTHS; do
    NUM_PROMPTS="${NUM_PROMPTS:-8}" MESSAGE="$MESSAGE" MAX_NEW_TOKENS="$LEN" \
      bash scripts/no_watermark.sh "outputs/no_watermark_${BIT_LABEL}bit_len${LEN}"
    CONTROL_DIRS+=("outputs/no_watermark_${BIT_LABEL}bit_len${LEN}")

    NUM_PROMPTS="${NUM_PROMPTS:-8}" MESSAGE="$MESSAGE" MAX_NEW_TOKENS="$LEN" \
      bash scripts/baseline.sh "outputs/mpac_1_${BIT_LABEL}bit_len${LEN}" 1.0
    INPUT_DIRS+=("outputs/mpac_1_${BIT_LABEL}bit_len${LEN}")

    NUM_PROMPTS="${NUM_PROMPTS:-8}" MESSAGE="$MESSAGE" MAX_NEW_TOKENS="$LEN" \
      bash scripts/baseline.sh "outputs/mpac_1_5_${BIT_LABEL}bit_len${LEN}" 1.5
    INPUT_DIRS+=("outputs/mpac_1_5_${BIT_LABEL}bit_len${LEN}")

    NUM_PROMPTS="${NUM_PROMPTS:-8}" MESSAGE="$MESSAGE" MAX_NEW_TOKENS="$LEN" \
      bash scripts/method.sh "outputs/bimark_${BIT_LABEL}bit_len${LEN}"
    INPUT_DIRS+=("outputs/bimark_${BIT_LABEL}bit_len${LEN}")
  done
done

if [ "$EVAL_LENGTHS" != "$GENERATE_LENGTHS" ]; then
  INPUT_DIRS=()
  CONTROL_DIRS=()

  for SPEC in $MESSAGE_SPECS; do
    BIT_LABEL="${SPEC%%:*}"
    MESSAGE="${SPEC#*:}"
    if [ "$BIT_LABEL" = "$SPEC" ]; then
      BIT_LABEL="${#MESSAGE}"
    fi

    for LEN in $EVAL_LENGTHS; do
      for RUN_DIR in \
        "outputs/mpac_1_${BIT_LABEL}bit_len${LEN}" \
        "outputs/mpac_1_5_${BIT_LABEL}bit_len${LEN}" \
        "outputs/bimark_${BIT_LABEL}bit_len${LEN}"; do
        if [ -s "$RUN_DIR/generation_text.jsonl" ]; then
          INPUT_DIRS+=("$RUN_DIR")
        fi
      done

      CONTROL_DIR="outputs/no_watermark_${BIT_LABEL}bit_len${LEN}"
      if [ -s "$CONTROL_DIR/generation_text.jsonl" ]; then
        CONTROL_DIRS+=("$CONTROL_DIR")
      fi
    done
  done
fi

# Write the official benchmark score first. The no-watermark control is useful
# diagnostics, but it is not part of scoring/reference.json.
bash scripts/evaluate.sh "${INPUT_DIRS[@]}" --compute-ppl
python eval/bimark_evaluator.py "${CONTROL_DIRS[@]}" --compute-ppl --output scoring/control_scores.json --details scoring/control_eval_details.json
