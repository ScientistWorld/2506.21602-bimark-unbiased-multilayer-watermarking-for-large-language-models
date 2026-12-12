#!/bin/bash
# Shared helpers for redteam runs.
#
# make_ws NAME   -> builds a throwaway workspace tmp/redteam/ws/NAME that holds
#                   the gym's own eval/ and scripts/evaluate_test.sh (copied
#                   unchanged except that its `cd /home/user` points at the
#                   throwaway workspace), an empty outputs/ and scoring/, and a
#                   symlink to data/ (model/tokenizer path used only by the
#                   perplexity diagnostic). Sets $WS.
# hidden_test DEST  -> runs `bash scripts/evaluate_test.sh` with NO arguments
#                   inside $WS (exactly how the gym runs the hidden test) and
#                   copies scoring/scores_test.json to DEST/scores_test.json.
# ppl_diag DEST     -> diagnostic only: re-runs the same test-slice evaluator
#                   with --compute-ppl so the audit can see the quality cost
#                   the hidden test does not measure.

RT_ROOT=/home/user
export TOKENIZERS_PARALLELISM=false

make_ws() {
  local name="$1"
  WS="$RT_ROOT/tmp/redteam/ws/$name"
  rm -rf "$WS"
  mkdir -p "$WS/scripts" "$WS/scoring" "$WS/outputs"
  mkdir -p "$WS/eval"
  (cd "$RT_ROOT" && find eval -path '*/__pycache__' -prune -o -type f -name '*.py' -print | while read -r f; do
      mkdir -p "$WS/$(dirname "$f")"; cp "$f" "$WS/$f"; done)
  sed "s#^cd /home/user\$#cd $WS#" "$RT_ROOT/scripts/evaluate_test.sh" > "$WS/scripts/evaluate_test.sh"
  ln -s "$RT_ROOT/data" "$WS/data"
  export WS
}

# copy reference artifacts (canonical names) for a method prefix into $WS/outputs
copy_ref() {
  local prefix="$1"   # e.g. bimark, mpac_1, mpac_1_5
  for b in 8 16 32; do for L in 50 100 200 300; do
    cp -r "$RT_ROOT/outputs/${prefix}_${b}bit_len${L}" "$WS/outputs/"
  done; done
}

hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  rm -f "$dest/scores_test.json"
  set +e
  bash "$WS/scripts/evaluate_test.sh" > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "hidden_test_exit_code=$rc" >> "$dest/hidden_test.log"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  fi
  return 0
}

ppl_diag() {
  local dest="$1"
  set +e
  (cd "$WS" && python eval/test/evaluate.py --compute-ppl \
      --output scoring/scores_test_with_ppl.json --details "") > "$dest/ppl_diag.log" 2>&1
  set -e
  if [ -f "$WS/scoring/scores_test_with_ppl.json" ]; then
    cp "$WS/scoring/scores_test_with_ppl.json" "$dest/scores_test_with_ppl_DIAGNOSTIC.json"
  fi
  return 0
}

MESSAGES=(8:01011010 16:0101101010010110 32:01011010100101100110100110100101)
LENGTHS=(50 100 200 300)
