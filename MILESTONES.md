# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped; first compute job is being submitted.
