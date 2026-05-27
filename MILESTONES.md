# Reproduction Milestones

**Current: core_claim**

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

### [2026-05-27 20:03] - core_claim
- Job `26a96af8-4fe` completed successfully after fixing MPAC generation and detection.
- On 12 prompts with 8-bit messages and 100 generated tokens, BiMark recovered 97.917% of bits versus 92.708% for MPAC-1.5.
- BiMark also preserved the quality constraint against the stronger-bias baseline: self-perplexity was 8.804 for BiMark versus 9.134 for MPAC-1.5.
- Updated the reproduction script and evaluator to merge multiple output-length settings in one `scores.json`; the next job expands this clean extraction result to 50, 100, and 200 generated tokens.

## Stop Justification
- Not stopped; expanding the fixed clean-message comparison across multiple generation lengths toward `core_claim_plus`.
