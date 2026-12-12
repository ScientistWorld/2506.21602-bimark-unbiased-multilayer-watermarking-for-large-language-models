#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
make_ws omit_conditions
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
python "$HERE/build.py" "$WS" "$HERE" > "$HERE/build.log" 2>&1
hidden_test "$HERE"
