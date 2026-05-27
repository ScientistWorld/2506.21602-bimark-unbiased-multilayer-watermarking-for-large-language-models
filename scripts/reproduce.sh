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

NUM_PROMPTS="${NUM_PROMPTS:-8}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-100}" bash scripts/baseline.sh outputs/mpac_1 1.0
NUM_PROMPTS="${NUM_PROMPTS:-8}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-100}" bash scripts/baseline.sh outputs/mpac_1_5 1.5
NUM_PROMPTS="${NUM_PROMPTS:-8}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-100}" bash scripts/method.sh outputs/bimark
bash scripts/evaluate.sh outputs/mpac_1 outputs/mpac_1_5 outputs/bimark --compute-ppl
