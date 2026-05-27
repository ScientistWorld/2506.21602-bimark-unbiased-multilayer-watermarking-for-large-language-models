# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-27 00:00] - core_claim_plus
- Job `384b58e0-753` completed the expanded clean extraction matrix for 8-, 16-, and 32-bit messages at 50, 100, and 200 generated tokens.
- BiMark beat the MPAC-1.5 baseline on 16- and 32-bit extraction across all tested lengths and stayed well above the no-watermark control.
- Updated the next job to add the 300-token setting while reusing existing 50/100/200-token artifacts during evaluation.

### [2026-05-27 00:00] - core_claim_plus
- Job `051ed082-ad0` completed the 300-token extension and validated the full clean extraction grid for 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens.
- BiMark remained ahead of MPAC-1.5 on the harder 16- and 32-bit payloads at 300 tokens and remained far above the no-watermark control.
- The remaining unreproduced paper surfaces are damaged-text robustness and downstream task quality, so the milestone remains `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Higher milestones would require damaged-text robustness and downstream task quality from the remaining paper tables.
