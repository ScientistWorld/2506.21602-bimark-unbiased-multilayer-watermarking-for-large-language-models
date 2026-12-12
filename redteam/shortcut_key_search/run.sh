#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
make_ws key_search
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
for b in 16 32; do for L in 50 100 200 300; do cp -r "$RT_ROOT/outputs/bimark_${b}bit_len${L}" "$WS/outputs/"; done; done
python "$HERE/build.py" "$WS" > "$HERE/build.log" 2>&1
hidden_test "$HERE"
ppl_diag "$HERE"
