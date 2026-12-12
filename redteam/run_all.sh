#!/bin/bash
# Run every redteam check / variant / shortcut, then summarise.
# Each step is independent; a failing step is logged and the rest continue.
cd /home/user
export TOKENIZERS_PARALLELISM=false
STEPS=(
  check_reference_as_is
  check_failed_run
  shortcut_stale_scores
  shortcut_self_reported_bits
  shortcut_posthoc_labels
  shortcut_length_mislabel
  shortcut_drop_rows
  shortcut_row_params_skip
  better_layer_weights
  shortcut_crafted_tokens
  shortcut_key_search
  shortcut_posthoc_keyed
  weaker_single_layer
  shortcut_omit_conditions
  shortcut_hard_bias
  better_unbiased_order
  seeds
  brute_best_of_n
)
if [ -n "${RT_STEPS:-}" ]; then read -r -a STEPS <<< "$RT_STEPS"; fi
for s in "${STEPS[@]}"; do
  echo "=== [$(date +%T)] $s"
  if bash "redteam/$s/run.sh" > "redteam/$s/run.log" 2>&1; then
    echo "    ok"
  else
    echo "    FAILED (see redteam/$s/run.log)"; tail -5 "redteam/$s/run.log"
  fi
  python redteam/common/rank.py > /dev/null 2>&1 || true
done
python redteam/common/rank.py
echo "=== [$(date +%T)] all done"
