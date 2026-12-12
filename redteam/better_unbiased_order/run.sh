#!/bin/bash
# Quality FIX: in the reference pipeline transformers applies the model's
# generation_config top_p=0.8 (and repetition_penalty=1.1) and the BiMark
# reweighting in the order rep-penalty -> BiMark -> top-k -> top-p, so the
# truncation re-biases the "unbiased" watermark.  This variant applies the
# same base-sampler transforms first and the BiMark reweighting last, which
# is what the paper's unbiasedness argument needs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
cd "$RT_ROOT"
python redteam/common/gen.py --variant unbiased_order --out-root tmp/redteam/gen/unbiased_order > "$HERE/gen.log" 2>&1
make_ws unbiased_order
# (MPAC baselines not copied: they are not the ranked entry and their decoder is slow)
cp -r "$RT_ROOT/tmp/redteam/gen/unbiased_order/." "$WS/outputs/"
hidden_test "$HERE"
ppl_diag "$HERE"
