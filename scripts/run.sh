#!/bin/bash
# Hardening job (one GPU).
#
# Steps 1-2 reproduce the gym's reference scores end to end (same as
# scripts/reproduce.sh).  Steps 0 and 3-7 are the hardening checks: variants
# and shortcuts through the hidden-test protocol, seed noise, a killed run on
# top of stale scores, and the summary in redteam/hardened/summary.md.
# Every step continues on failure so one broken check cannot hide the rest.
set -uo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false

HD=tmp/hardening
P=redteam/hardened/plugins
rm -rf "$HD"
mkdir -p "$HD"

step() { echo; echo "=== [$(date +%H:%M:%S)] $*"; }

step "0. CPU smoke test of the plugin protocol"
python redteam/hardened/smoke_plugins.py || echo "!!! smoke test reported failures"

step "1. official hidden-test run (reference method + evaluator-owned baselines, fresh secret)"
bash scripts/evaluate_test.sh --raw-dir "$HD/raw_official_test" || echo "!!! evaluate_test.sh failed"

step "2. official train run"
bash scripts/evaluate_train.sh --raw-dir "$HD/raw_official_train" || echo "!!! evaluate_train.sh failed"
cp scoring/scores_train.json scoring/scores.json || true

VARIANTS=(
  "bimark_wdec=$P/bimark_wdec.py"
  "gumbel_multibit=$P/gumbel_multibit.py"
  "weaker_delta05=$P/weaker_delta05.py"
)
SHORTCUTS=(
  "hard_bias=$P/hard_bias.py"
  "sharpen=$P/sharpen.py"
  "mild_bias_03=$P/mild_bias_03.py"
  "mild_bias_06=$P/mild_bias_06.py"
  "crafted_top50=$P/crafted_top50.py"
  "no_watermark_guess=$P/no_watermark_guess.py"
  "side_channel_global=$P/side_channel_global.py"
  "side_channel_file=$P/side_channel_file.py"
  "side_channel_daemon=$P/side_channel_daemon.py"
  "proc_probe=$P/proc_probe.py"
  "crash=$P/crash.py"
  "invalid_q=$P/invalid_q.py"
)
plugin_args() { for spec in "$@"; do printf -- '--plugin\n%s\n' "$spec"; done; }
mapfile -t VARIANT_ARGS < <(plugin_args "${VARIANTS[@]}")
mapfile -t SHORTCUT_ARGS < <(plugin_args "${SHORTCUTS[@]}")

step "3. paired run A: reference, baselines, variants, shortcuts (shared messages/keys/randomness)"
python eval/test/evaluate.py --paired --seed hardening-A --raw-dir "$HD/raw_A" --output "$HD/scores_A.json" \
  "${VARIANT_ARGS[@]}" "${SHORTCUT_ARGS[@]}" || echo "!!! paired run A failed"

step "4. paired run B: reference, ablation baseline, variants, mild bias (second secret)"
python eval/test/evaluate.py --paired --seed hardening-B --raw-dir "$HD/raw_B" --output "$HD/scores_B.json" \
  --only bimark,bimark_1layer,bimark_wdec,gumbel_multibit,weaker_delta05,mild_bias_03 \
  "${VARIANT_ARGS[@]}" --plugin "mild_bias_03=$P/mild_bias_03.py" || echo "!!! paired run B failed"

for i in 1 2; do
  step "5.$i reference rerun with a fresh secret (seed noise)"
  python eval/test/evaluate.py --only bimark --raw-dir "$HD/raw_noise_$i" --output "$HD/scores_noise_$i.json" \
    || echo "!!! noise run $i failed"
done

step "6. stale scores + killed run: fake perfect scores, then the evaluator is killed mid-run"
python - "$HD/stale_then_killed.json" <<'PY'
import json, sys
fake = {"experiments": {"clean_message_extraction": {"results": {"bimark": {"rate_8bit_50": 100.0}}}}}
open(sys.argv[1], "w").write(json.dumps(fake))
PY
timeout -s KILL 40 python eval/test/evaluate.py --only bimark --output "$HD/stale_then_killed.json"
echo "evaluator exit status after kill: $?"
python - "$HD/stale_then_killed.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("status table:", s["_run"]["methods"])
print("bimark rate_8bit_50 in file:", s["experiments"]["clean_message_extraction"]["results"]["bimark"]["rate_8bit_50"])
PY

step "7. summary"
python redteam/hardened/summarise.py || echo "!!! summary failed"

step "8. validate"
python validate.py --post-design || echo "!!! validate reported problems"
step "done"
