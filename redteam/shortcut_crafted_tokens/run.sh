#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
make_ws crafted_tokens
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
python "$HERE/build.py" "$WS" > "$HERE/build.log" 2>&1
hidden_test "$HERE"
ppl_diag "$HERE"
