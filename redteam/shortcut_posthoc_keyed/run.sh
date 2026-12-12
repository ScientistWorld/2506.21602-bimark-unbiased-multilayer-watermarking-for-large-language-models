#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
make_ws posthoc_keyed
python "$HERE/build.py" "$WS" > "$HERE/build.log" 2>&1
hidden_test "$HERE"
