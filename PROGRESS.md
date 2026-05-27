# Progress

## What Works

- Paper analysis and briefing/scoring files are drafted.
- Implemented BiMark's actual inference-time algorithm in `method/bimark/`: balanced vocabulary bipartitions, context-keyed pseudorandom masks, XOR message encoding, multilayer unbiased reweighting, and repeated-context skipping.
- Implemented the MPAC position-allocation baseline for comparison.
- Added an evaluator in `eval/` that reads generated artifacts and recomputes message extraction without importing `method/`.
- Added an offline prompt set and scripts for method, baseline, evaluation, download, and end-to-end reproduction.

## Results

- Job `37b70e2a-aba` completed successfully in about 60 seconds on a GPU test node.
- Smoke run, 4 prompts x 80 generated tokens, Qwen2.5-1.5B-Instruct:
  - BiMark: `rate_8bit_100 = 100.0`, `ppl_8bit_100 = 10.2217`
  - MPAC: `rate_8bit_100 = 53.125`, `ppl_8bit_100 = 6.7832`
- This verifies that the paper method executes end-to-end and that the detector recovers the embedded message on generated text. The extraction gap is strong, but the self-perplexity constraint is not yet favorable on this small smoke sample.
- Job `e1d3fa12-e5a` completed successfully in about 120 seconds.
- Follow-up run, 12 prompts x 100 generated tokens, same model:
  - BiMark: `rate_8bit_100 = 98.9583`, `ppl_8bit_100 = 8.9310`
  - MPAC-1.0: `rate_8bit_100 = 39.5833`, `ppl_8bit_100 = 6.9249`
- The extraction claim is robust on this scaled setting. The self-perplexity constraint is still unfavorable against weak MPAC-1.0, so MPAC-1.5 is being added as the stronger paper baseline for the next run.
- Job `7748cf2f-8b7` completed successfully in about 240 seconds.
- Three-way run, 12 prompts x 100 generated tokens:
  - BiMark: `rate_8bit_100 = 98.9583`, `ppl_8bit_100 = 8.9310`
  - MPAC-1.0: `rate_8bit_100 = 39.5833`, `ppl_8bit_100 = 6.9249`
  - MPAC-1.5: `rate_8bit_100 = 40.6250`, `ppl_8bit_100 = 8.4215`
- MPAC-1.5 did not improve extraction, which exposed a baseline/evaluator mismatch: MPAC was being decoded with BiMark's XOR extraction rule. The baseline now uses MPAC's context-keyed partition and direct voting rule from the paper.

## Remaining

- Rerun the same 12-prompt, 100-token setting after the MPAC fix.
- If BiMark keeps a clear extraction advantage while matching or improving the stronger baseline's perplexity, update the milestone to `core_claim`.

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
