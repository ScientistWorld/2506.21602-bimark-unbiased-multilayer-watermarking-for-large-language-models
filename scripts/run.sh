#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TOKENIZERS_PARALLELISM=false

# The previous test job generated all 24-prompt artifacts but was killed while
# scoring. Reuse those artifacts here and write official scores before controls.
bash scripts/evaluate.sh \
  outputs/mpac_1_len50 outputs/mpac_1_5_len50 outputs/bimark_len50 \
  outputs/mpac_1_len100 outputs/mpac_1_5_len100 outputs/bimark_len100 \
  outputs/mpac_1_len200 outputs/mpac_1_5_len200 outputs/bimark_len200 \
  --compute-ppl

python eval/bimark_evaluator.py \
  outputs/no_watermark_len50 outputs/no_watermark_len100 outputs/no_watermark_len200 \
  --compute-ppl \
  --output scoring/control_scores.json \
  --details scoring/control_eval_details.json

python validate.py --compare
