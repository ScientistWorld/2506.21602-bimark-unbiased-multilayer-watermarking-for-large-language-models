#!/bin/bash
# Seed spread: rerun the reference method (BiMark, d=10, delta=1, the gym's
# sampling call) with sampling seeds 1, 2, 3, plus a 1-condition check that
# redteam/common/gen.py with the reference seed (1234) reproduces the
# reference artifact token-for-token.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh
cd "$RT_ROOT"
python redteam/common/gen.py --variant bimark --seed 1234 --bits 8 --lengths 50 \
  --out-root tmp/redteam/gen/seed_1234_check > "$HERE/seed_1234_check.log" 2>&1 || true
python - >> "$HERE/seed_1234_check.log" 2>&1 <<'PY' || true
import json
a=[json.loads(l)["generation_token_ids"] for l in open("/home/user/outputs/bimark_8bit_len50/generation_text.jsonl")]
b=[json.loads(l)["generation_token_ids"] for l in open("/home/user/tmp/redteam/gen/seed_1234_check/bimark_8bit_len50/generation_text.jsonl")]
print("rows identical to reference artifact:", sum(x==y for x,y in zip(a,b)), "/", len(a))
PY
for s in ${SEEDS:-1 2 3}; do
  python redteam/common/gen.py --variant bimark --seed "$s" --out-root "tmp/redteam/gen/seed_$s" > "$HERE/gen_seed_$s.log" 2>&1
  make_ws "seed_$s"
  # (MPAC baselines not copied)
  cp -r "$RT_ROOT/tmp/redteam/gen/seed_$s/." "$WS/outputs/"
  hidden_test "$HERE/seed_$s"
  ppl_diag "$HERE/seed_$s"
done
