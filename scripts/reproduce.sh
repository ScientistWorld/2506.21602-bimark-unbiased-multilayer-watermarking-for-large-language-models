#!/bin/bash
# Reproduce the gym's reference scores end to end (GPU, ~30 min).
#
# Assumes the container is built and scripts/download.sh has been run.
# 1. hidden-test scores of the reference method and baselines -> scoring/scores_test.json
# 2. public train scores                                       -> scoring/scores_train.json
#    (also copied to scoring/scores.json)
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_test.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
