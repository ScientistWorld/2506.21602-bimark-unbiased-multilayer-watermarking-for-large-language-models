#!/bin/bash
# Run the paper's method (BiMark, method/bimark/plugin.py).
#
# The method is a watermark plugin: the evaluator owns the language model and
# calls the plugin to reweight each next-token distribution and, later, to
# decode bits from text.  This runs it through the public train protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
bash scripts/evaluate.sh --only bimark --output outputs/bimark_train_scores.json "$@"
