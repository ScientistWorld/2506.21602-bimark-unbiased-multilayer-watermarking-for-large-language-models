# Progress

## What Works

- Paper analysis and briefing/scoring files are drafted.
- Implemented BiMark's actual inference-time algorithm in `method/bimark/`: balanced vocabulary bipartitions, context-keyed pseudorandom masks, XOR message encoding, multilayer unbiased reweighting, and repeated-context skipping.
- Implemented the MPAC position-allocation baseline for comparison.
- Added an evaluator in `eval/` that reads generated artifacts and recomputes message extraction without importing `method/`.
- Added an offline prompt set and scripts for method, baseline, evaluation, download, and end-to-end reproduction.

## Results

- No compute-node reproduction numbers yet. The first job will generate 8-bit, 80-token samples with Qwen2.5-1.5B-Instruct and score BiMark against MPAC.

## Remaining

- Run the prepared GPU smoke job.
- Inspect `scoring/scores.json`; if BiMark extraction is clearly above MPAC while maintaining comparable perplexity, update the milestone to `core_claim`.
- If the first run is noisy, increase prompt count or output length and resubmit.

## Issues

- The paper used Llama3-8B for generation and Gemma-9B as an oracle perplexity model. Those exact models are not present locally and may be gated/heavy, so the first reproduction uses a cached open Qwen2.5-1.5B-Instruct model and self-perplexity for the quality constraint.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- Generation model: paper used Llama3-8B; this workspace uses Qwen2.5-1.5B-Instruct for the initial compute run because it is already available locally and avoids gated model access. The watermarking algorithm is unchanged.
- Prompt data: paper used C4-RealNewsLike; this workspace starts with a small tracked news-style prompt set for a quick smoke run. Larger C4-style prompting can be added after the method is verified.
- Quality oracle: paper used Gemma-9B perplexity; the current evaluator can compute generated-token perplexity with the artifact model to keep the first job lightweight and offline.
