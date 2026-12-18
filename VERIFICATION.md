# Verification Report

> Superseded by `HARDENING.md` (iteration 11): the artifact-based evaluator described below was replaced by a plugin-running evaluator with secret messages and an exact unbiasedness constraint. The text below is kept as history.

## Initial Assessment

The workspace started at `core_claim_plus` with a working implementation of the paper's inference-time multi-bit watermarking method, a scored clean extraction grid, train/test split artifacts, and a recently added damaged-text robustness evaluator. The claimed milestone remains justified by the clean extraction results: the paper method is implemented directly, scores are produced from generated artifacts, and the no-watermark diagnostic stays near chance.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` still listed downstream quality even though `scores.json` does not score that experiment. This made the active experiment documentation broader than the scored gym surface.
- Minor: the train/test evaluators would inherit the new damaged-text scoring path if rerun, while the committed train/test score files intentionally cover only the clean extraction split.
- Minor: `scoring/TARGETS.md` referred to a pending CPU job and a method-specific folder name instead of describing the active damaged-text target generically.
- Minor: `scores.json` had not yet been updated with the damaged-text robustness scores after that evaluator was added.

No critical issues were found. `validate.py --compare` still emits a static warning about `np.random.default_rng`; I reviewed this path and it is a false positive for this benchmark. The evaluator reads generated artifacts under `outputs/` and reconstructs the public extraction statistic without importing `method/`.

## Fixes Applied

- Ran the damaged-text scoring path from existing 8-bit artifacts, merged `damaged_8bit_extraction` into `scoring/scores.json`, and revalidated the workspace.
- Updated `scoring/EXPERIMENTS.md` so it matches the experiments currently present in `scores.json`.
- Updated `scoring/TARGETS.md` to describe the damaged-text target without method-specific job wording.
- Updated `eval/train/evaluate.py` and `eval/test/evaluate.py` so split evaluation remains clean-extraction only unless explicitly extended later.
- Updated `PROGRESS.md`, `MILESTONES.md`, and `CHECKLIST.md` to record the final verification state and the limitation of the damaged-text proxy.
- Verified the HuggingFace download URLs in `scripts/download.sh` with `curl -I -L`.

## Final Judgment

This workspace is ready to serve as a research gym. Improve-mode agents can use the implemented method, existing baselines, and scored clean plus damaged extraction surfaces. From-scratch-mode agents can use the problem statement, tracked prompt data, evaluator contract, constraints, and directions without importing method code.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: damaged-text robustness is scored with an offline token-substitution proxy and does not reproduce the paper's synonym-substitution robustness numbers; downstream task quality remains reference-only.
