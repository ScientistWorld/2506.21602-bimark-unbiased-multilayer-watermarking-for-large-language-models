#!/bin/bash
# Hidden-test evaluation.
#
# Runs every method plugin on disk (method/<name>/plugin.py) together with the
# evaluator-owned baselines on the held-out prompts, with fresh secret
# messages/keys, and writes scoring/scores_test.json.  Takes no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
export TOKENIZERS_PARALLELISM=false
python eval/test/evaluate.py "$@"
