# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a working BiMark reproduction, valid `scores.json`, train/test split artifacts, and a done action already set. The claimed milestone was justified: the actual inference-time watermarking algorithm is implemented, the active clean extraction grid is scored, and the no-watermark diagnostic remains near chance.

## Issues Found

- Minor: `PROGRESS.md` had the Deviations from Paper section inside an unclosed HTML comment, hiding important scale and resource substitutions from future agents.
- Minor: `scoring/EXPERIMENTS.md`, `TARGETS.md`, and `CONSTRAINTS.md` included more method-specific wording than necessary for from-scratch users.
- Minor: `scripts/evaluate.sh` required explicit artifact paths. It was reusable, but less convenient as a standalone evaluator than the train/test scripts.

No critical issues were found. The remaining `validate.py` warning about `np.random.default_rng` is a static false positive for this benchmark: the evaluator reads generated artifacts and reconstructs the public extraction rule without importing `method/`.

## Fixes Applied

- Made the deviations in `PROGRESS.md` visible and explicit, including the model, prompt data, quality oracle, and hyperparameter notes.
- Tightened method-agnostic wording in the scoring guidance files while preserving the benchmark constraints.
- Added output-artifact discovery to `eval/bimark_evaluator.py`, so `scripts/evaluate.sh` can run with either explicit artifact paths or discovered `outputs/*` artifacts.

## Final Judgment

This workspace is ready to serve as a research gym. Improve-mode agents can use the implemented method, existing outputs, and scored baseline grid. From-scratch-mode agents can use the method-agnostic problem statement, data, evaluator contract, and constraints without needing to import or inspect the paper implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active scoring covers the scaled clean extraction benchmark only; damaged-text robustness and downstream task quality remain reference-only.
