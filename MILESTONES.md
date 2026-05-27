# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 19:35] - none
- Read the BiMark paper and identified the core algorithm: fixed balanced vocabulary bipartitions, XOR-enhanced position allocation, multilayer bit-flip unbiased reweighting, and voting-based extraction.
- Added a local implementation of the paper method, an MPAC baseline, reusable prompt data, standalone evaluation, environment dependencies, and run/download scripts.
- Prepared the first GPU smoke job to verify end-to-end generation and scoring.

### [2026-05-27 19:40] - method_runs
- Job `37b70e2a-aba` completed successfully on one GPU test node.
- BiMark and MPAC generated 8-bit, 80-token samples with Qwen2.5-1.5B-Instruct and the evaluator wrote `scoring/scores.json`.
- Smoke result: BiMark extraction was 100.0%, MPAC extraction was 53.125%; BiMark self-perplexity was higher than MPAC on this tiny run, so the quality constraint needs a larger follow-up before claiming `core_claim`.

### [2026-05-27 19:45] - method_runs
- Job `e1d3fa12-e5a` completed successfully on the 12-prompt, 100-token setting.
- BiMark recovered 98.958% of 8-bit messages versus 39.583% for MPAC-1.0.
- Self-perplexity remained higher for BiMark than MPAC-1.0, so the next run adds the paper's stronger MPAC-1.5 baseline before deciding whether the core extraction-quality trade-off is reproduced.

### [2026-05-27 19:53] - method_runs
- Job `7748cf2f-8b7` completed successfully with MPAC-1.0, MPAC-1.5, and BiMark.
- MPAC-1.5 still scored near random extraction, revealing that the baseline was being decoded with BiMark's XOR extraction rule.
- Updated MPAC to use its paper-described context-keyed partition and direct voting detector; resubmitting before claiming a higher milestone.

## Stop Justification
- Not stopped; rerunning after fixing the MPAC baseline/detector mismatch.
