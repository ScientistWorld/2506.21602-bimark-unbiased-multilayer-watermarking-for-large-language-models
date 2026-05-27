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
