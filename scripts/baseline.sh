#!/bin/bash
# Run the evaluator-owned baselines (MPAC delta 1.0 / 1.5, single-layer
# bit-flip ablation) and the unwatermarked control through the public train
# protocol.  Baselines live in eval/train/baselines/ so they are fixed by eval/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
bash scripts/evaluate.sh --only mpac_1,mpac_1_5,bimark_1layer,no_watermark --output outputs/baselines_train_scores.json "$@"
