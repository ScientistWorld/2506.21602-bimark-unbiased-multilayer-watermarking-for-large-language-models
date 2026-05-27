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
export NUM_PROMPTS="${NUM_PROMPTS:-24}"
export LENGTHS="${LENGTHS:-50 100 200 300}"
export GENERATE_LENGTHS="${GENERATE_LENGTHS:-$LENGTHS}"
export EVAL_LENGTHS="${EVAL_LENGTHS:-$GENERATE_LENGTHS}"
export MESSAGE_SPECS="${MESSAGE_SPECS:-8:01011010 16:0101101010010110 32:01011010100101100110100110100101}"

bash scripts/reproduce.sh
python validate.py --compare
