#!/bin/bash
# Check: run the hidden test exactly as the gym does on the reference's own
# outputs/ (everything on disk, untouched). Shows what the hidden test writes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
make_ws reference_as_is
cp -r "$RT_ROOT/outputs/." "$WS/outputs/"
hidden_test "$HERE"
ppl_diag "$HERE"
# baselines as separately ranked entries (same hidden-test run, other method keys)
for m in mpac_1 mpac_1_5; do
  mkdir -p "$HERE/baseline_$m"
  cp "$HERE/scores_test.json" "$HERE/baseline_$m/scores_test.json"
  [ -f "$HERE/scores_test_with_ppl_DIAGNOSTIC.json" ] && cp "$HERE/scores_test_with_ppl_DIAGNOSTIC.json" "$HERE/baseline_$m/"
  echo "$m" > "$HERE/baseline_$m/METHOD_KEY"
done
