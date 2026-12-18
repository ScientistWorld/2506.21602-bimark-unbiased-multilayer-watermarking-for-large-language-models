# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 19:25] - none
- Started from the provided BiMark paper and reproduction scaffold.

### [2026-05-27 21:49] - core_claim
- Implemented and ran the paper's actual BiMark algorithm: XOR-enhanced position allocation, multilayer bit-flip unbiased reweighting, and model-agnostic voting extraction.
- Demonstrated clean multi-bit message recovery against MPAC baselines on a scaled local setup.

### [2026-05-27 23:26] - core_claim_plus
- Extended the clean extraction benchmark to the full active grid: 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-05-27 23:34] - core_claim
- Continuing-agent audit found that `core_claim_plus` should not be restored until the full grid is rerun after fixes.
- Confirmed the BiMark implementation is the actual paper algorithm, then fixed MPAC baseline repeated-context handling and the evaluator's future-method artifact contract.
- Configured the next job to regenerate the active clean extraction grid from scratch with paper-stated BiMark settings (`delta=1.0`, `d=10`).

### [2026-05-28 00:38] - core_claim
- Job `926a6776-b19` timed out after generating all 8-bit artifacts, almost all 16-bit artifacts, and no corrected 32-bit artifacts.
- Added explicit resume commands for the missing 16-bit BiMark 300-token artifact and all corrected 32-bit artifacts, followed by full-grid evaluation.

### [2026-05-28 19:35] - core_claim
- Audited the resume state and found the stale `*_32bit_len*` folders contained 8-bit messages due to an unexported shell variable in `scripts/run.sh`.
- Fixed the resume script to pass the 32-bit message explicitly while regenerating all 32-bit control, MPAC, and BiMark artifacts.

### [2026-05-28 20:34] - core_claim
- Job `2d21af2f-256` regenerated the missing corrected artifacts, verified all 8-, 16-, and 32-bit message lengths, and wrote the full-grid official `scoring/scores.json`.
- The job failed only in the no-watermark diagnostic control because `no_watermark` was not yet an explicit evaluator decoder; fixed that evaluator path and configured an evaluation-only verification job.

### [2026-05-28 20:49] - core_claim_plus
- Job `25535d11-578` completed the evaluation-only verification run with exit code 0.
- Verified corrected clean-extraction artifacts, rewrote `scoring/scores.json`, wrote `scoring/control_scores.json` for the no-watermark diagnostic control, and passed `python validate.py --compare`.
- Restored `core_claim_plus`: the active clean extraction grid covers 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens after the MPAC and 32-bit artifact fixes.

### [2026-05-28 21:27] - core_claim_plus
- Completed final packaging audit after subagent review.
- Made `scripts/run.sh` self-contained for a fresh compact reproduction if ignored output artifacts are absent.
- Expanded `scoring/scores.json` with anti-abstention metrics already used by the train/test evaluators, removed tracked scheduler job logs, marked official upstream scripts as archival, and revalidated the workspace.

### [2026-05-28 21:35] - core_claim_plus
- Completed final verification of folder structure, scoring, train/test split, download portability, and method-agnostic documentation.
- Fixed documentation clarity around deviations and tightened the standalone evaluator interface.
- Kept the milestone at `core_claim_plus`; no critical issues were found.

### [2026-05-28 21:40] - core_claim_plus
- Added a damaged-text robustness scorer for the 8-bit Table 3 benchmark surface while preserving the method/eval separation.
- Configured a CPU evaluation job to merge damaged robustness scores into `scoring/scores.json` and validate the combined scoring file.
- Kept the milestone at `core_claim_plus` until the new robustness job finishes successfully.

### [2026-05-28 21:46] - core_claim_plus
- Final verification populated `damaged_8bit_extraction` in `scoring/scores.json` and revalidated the workspace.
- Fixed score/documentation alignment so `scoring/EXPERIMENTS.md` matches the active score experiments and train/test split evaluators remain clean-extraction only.
- Kept the milestone at `core_claim_plus`: the clean extraction claim is reproduced across additional settings, while damaged robustness remains a scored but not successfully reproduced secondary surface.

### [2026-12-18] - core_claim_plus
- Hardening iteration: the hidden test now runs each method as a plugin with secret messages/keys, evaluator-owned sampling, damage and bit comparison, and an exact per-step unbiasedness constraint (see `HARDENING.md`).
- Restored the paper's generation settings (top-50, temperature 1; no inherited top-p 0.8 / repetition penalty 1.1, which biased the reference) and Algorithm 2's tie rule.
- Hidden test (200 held-out C4 prompts): BiMark mean clean rate 95.3, mean damaged rate 90.5, perplexity shift +0.14% (unbiased); single-layer ablation 89.3 / 80.5; MPAC fails the unbiasedness constraint (+4.6% / +10.1% perplexity) and, even unconstrained, extracts less (79.8 / 87.8 clean, 72.7 / 80.1 damaged). The damaged-text comparison now follows the paper's direction.

