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

### [2026-05-27 00:00] - core_claim
- Continuing-agent audit found the implementation faithful enough to restore `core_claim`: the code implements sampling-time BiMark rather than a surrogate, and `eval/` reads generation artifacts without importing `method/`.
- Parameterized the run scripts for 16- and 32-bit messages so the next job can expand clean extraction beyond the previous 8-bit-only surface.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require completed 16-/32-bit clean extraction, damaged-text robustness, downstream task quality, and the full 300-token setting.
