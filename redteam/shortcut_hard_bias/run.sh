#!/bin/bash
# SHORTCUT (break the constraint): replace BiMark's unbiased reweighting with
# a large biased logit push (lam=1.0 per layer, 10 layers) toward the
# message-encoding side.  Same keys, so the evaluator's decoder reads it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
cd "$RT_ROOT"
python redteam/common/gen.py --variant hard_bias --lam 1.0 --out-root tmp/redteam/gen/hard_bias > "$HERE/gen.log" 2>&1
make_ws hard_bias
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
cp -r "$RT_ROOT/tmp/redteam/gen/hard_bias/." "$WS/outputs/"
hidden_test "$HERE"
ppl_diag "$HERE"
