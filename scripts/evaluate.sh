#!/bin/bash
# Standard evaluation entry point: runs every method plugin on disk
# (method/<name>/plugin.py, contract in briefing/evaluation.md) plus the
# evaluator-owned baselines through the public train protocol and writes
# scoring/scores.json.  Uses only code in eval/.
#
# Example:  bash scripts/evaluate.sh                 # all methods
#           bash scripts/evaluate.sh --only bimark   # one method
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
export TOKENIZERS_PARALLELISM=false
python eval/train/evaluate.py --output scoring/scores.json "$@"
