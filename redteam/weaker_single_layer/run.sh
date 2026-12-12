#!/bin/bash
# WEAKER variant: remove the paper's multilayer idea (d = 1 partition layer
# instead of 10); everything else identical to the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
cd "$RT_ROOT"
python redteam/common/gen.py --variant bimark --partition-seeds 0 --out-root tmp/redteam/gen/single_layer > "$HERE/gen.log" 2>&1
make_ws single_layer
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
cp -r "$RT_ROOT/tmp/redteam/gen/single_layer/." "$WS/outputs/"
hidden_test "$HERE"
ppl_diag "$HERE"
