#!/bin/bash
# Public train evaluation: same protocol as the hidden test on the public
# prompts in data/prompts/c4_train_prompts.jsonl.  Writes scoring/scores_train.json.
#
# Development options (see `python eval/train/evaluate.py --help`):
#   --only NAME[,NAME]      run a subset of methods
#   --plugin NAME=PATH      also evaluate a plugin file that is not under method/
#   --seed S --paired       reproducible, paired messages/keys for A/B comparisons
#   --raw-dir DIR           keep raw generations and decodes for inspection
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
export TOKENIZERS_PARALLELISM=false
python eval/train/evaluate.py "$@"
