# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`, while the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for train/test cross-imports and hardcoded method defaults. The split evaluators load only the neutral `eval/bimark_evaluator.py` helper and discover artifacts from `outputs/`.
- Checked for paper-agreement metrics in `scoring/reference.json`; no active metric is shaped as deviation from the paper's published values.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changed

- Removed the held-out evaluator's dependency on `scoring/scores_train.json`. The test slice now discovers method artifacts from disk directly, avoiding stale visible-train scores filtering out a final method.
- Added deterministic artifact de-duplication during default discovery so duplicate output folders for the same method, message length, and generation length cannot silently overwrite one another's metric keys. Canonical `*{bits}bit_len{length}*` paths are preferred when duplicates exist.
- Added three anti-shortcut clean-extraction metrics per bit/length condition:
  - `resolved_rate_*`: rewards accuracy on bits a method actually resolves.
  - `unresolved_fraction_*`: penalizes abstention or undecided bits.
  - `bottom_quartile_rate_*`: measures worst-quartile sample recovery to expose prompt-specific overfitting hidden by a mean.
- Updated `scoring/reference.json` so every metric entry has `higher_is_better`, `coefficient`, and `description`.
- Tightened `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `set -euo pipefail`.

## Runtime Concerns For Runner

- The new anti-shortcut metrics are computed from the same artifact rows as the original extraction rate, so train/test cost should stay unchanged except for any existing `--compute-ppl` path.
- The evaluator still accepts `decoded_bits` or `predicted_bits` for unknown method names because otherwise arbitrary future methods have no scoring interface. This remains a possible artifact-level shortcut if a method copies target bits into predictions; the held-out row split catches train-only memorization but cannot prove that custom predictions were produced from text alone.
- The split uses a deterministic hash over row identity. If future agents can infer or view held-out split code, they can target the complement; the benchmark should keep `eval/test/` hidden during development.
