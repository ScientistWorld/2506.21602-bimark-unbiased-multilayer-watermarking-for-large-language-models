# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - method_runs
- Implemented BiMark's actual inference-time algorithm: balanced vocabulary bipartitions, context-keyed one-time-pad masks, XOR message encoding, multilayer bit-flip unbiased reweighting, and repeated-context skipping.
- Verified end-to-end generation and model-agnostic extraction on a GPU test job.

### [2026-05-27 00:00] - core_claim
- Ran clean 8-bit message extraction on 24 news-style prompts at 50, 100, and 200 generated tokens using Qwen2.5-1.5B-Instruct.
- BiMark recovered messages above the unwatermarked control and improved extraction over MPAC-1.5 at 50 and 100 tokens while matching it at 200 tokens.
- Packaged the reusable environment with method, baseline, evaluator, scripts, reference scores, reproduced scores, and benchmark guidance.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require adding damaged-text robustness, downstream task quality, and the full 8/16/32-bit by 50/100/200/300-token matrix.
