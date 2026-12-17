# Overview

- **Paper ID:** 2506.21602
- **Title:** BiMark: Unbiased Multilayer Watermarking for Large Language Models
- **Domain:** LLM watermarking / AI-generated text provenance
- **TL;DR:** BiMark embeds extractable multi-bit messages into LLM-generated text while preserving text quality and allowing detection without access to the generating model.

## Short Summary

The paper studies inference-time watermarking for LLM text where a watermark should carry useful provenance bits, remain recoverable from short outputs, and avoid degrading generated text. Existing multi-bit methods can recover messages but often trade away quality, while many quality-preserving methods do not support message extraction. BiMark combines unbiased reweighting, multiple independent watermarking layers, and message encoding so that message bits can be extracted from generated text using only the text and secret key material. The main evidence comes from extraction-rate and perplexity comparisons against MPAC, robustness to synonym substitution, and downstream summarization and translation quality.

## Key Results

- On clean C4-RealNewslike generations, BiMark reports higher message extraction rates than MPAC for 8-, 16-, and 32-bit messages while also reporting lower perplexity.
- Under synonym substitution damage, BiMark reports higher 8-bit extraction rates than MPAC across damage ratios from 0.1 to 0.3 and lengths from 25 to 300 tokens.
- On summarization and machine translation, BiMark reports downstream task scores comparable to no-watermark and other quality-preserving watermark baselines.

---

# Problem Definition

## Research Question

Can generated LLM text carry a recoverable multi-bit provenance message while preserving the utility and fluency of the generated text, and can that message be extracted without access to the generating model?

## Why It Matters

Practical AI-text provenance needs more than binary detection. A useful watermark should encode metadata such as source, time, or policy information, work on short generated passages, survive light text edits, and avoid harming downstream uses of the generated text.

## Success Criteria

A successful system should recover embedded bits at high accuracy across message lengths and output lengths, maintain low perplexity or comparable downstream task quality relative to unwatermarked text, and remain robust when text is lightly damaged. Evaluation should include both benefit metrics, such as extraction rate, and constraint metrics, such as perplexity and downstream task scores.

---

# Paper's Method

## Key Contribution

BiMark is an inference-time multi-bit LLM watermarking framework designed to jointly support text quality preservation, model-agnostic detection, and message extraction.

## Approach

The method modifies token sampling during generation. It partitions the vocabulary using secret-key pseudorandom functions, uses fair bit flips to make the reweighting unbiased in expectation, applies multiple independent reweighting layers to strengthen the detectable signal, and encodes message bits with an XOR-style position-allocation scheme. During detection, the system reconstructs the same keyed token partitions from the observed text and recovers each message bit by accumulating votes.

## Main Claims

The primary claim is that BiMark improves multi-bit message extraction, especially for short outputs and longer messages, without the quality degradation seen in prior multi-bit watermarking. Secondary claims are that the watermark remains more recoverable after synonym-substitution damage and that downstream summarization and translation performance stays comparable to unwatermarked text and quality-preserving watermark baselines.

---

# Evaluation

## Metrics

- **Message extraction rate:** percentage of embedded bits correctly recovered from generated text. Higher is better.
- **Perplexity:** oracle-model perplexity of generated text, used as a generation-quality proxy. Lower is better.
- **Damaged-text extraction rate:** message extraction rate after synonym substitution damage. Higher is better.
- **Downstream task quality:** BERTScore-F1 and ROUGE-1 for summarization, and BERTScore-F1 and BLEU for translation. Higher is better.

## Baselines and Targets

The main multi-bit baseline is MPAC with two watermark strengths, reported as MPAC (1) and MPAC (1.5). Quality preservation is compared against no watermark and watermarking baselines including Soft Red List, Gumbel Sampling, gamma-Reweight, DiPmark, and SynthID. Paper target values are stored in `scoring/reference.json` from Tables 2-4.

## Evaluation Protocol

For clean multi-bit watermarking, evaluate generated text at 8-, 16-, and 32-bit message lengths and 50, 100, 200, and 300 token output lengths. Report extraction rate and perplexity for every condition. For damaged-text robustness, evaluate 8-bit messages after synonym substitution damage at ratios 0.1, 0.2, and 0.3 over output lengths from 25 to 300 tokens. For task-quality preservation, evaluate summarization and translation outputs using the task metrics reported by the paper. All methods should use the same prompts, output lengths, tokenizer, random seeds where applicable, and evaluation preprocessing.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 31m | **GPU**: 1.5h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-27 20:26] - core_claim
- Job `cde8bcc4-56c` completed successfully on 50, 100, and 200 generated-token settings.
- BiMark recovered more message bits than both MPAC baselines at every tested length: 96.875%, 97.917%, and 100.000% for 50, 100, and 200 tokens.
- The self-perplexity constraint was favorable against MPAC-1.5 at 100 tokens but not at 50 or 200 tokens on this 12-prompt sweep, so the milestone remains `core_claim`.
- Added an unwatermarked control and increased the next sweep to 24 prompts to reduce quality-metric noise before claiming `core_claim_plus`.

### [2026-05-27 20:42] - core_claim
- Job `594213d7-f32` completed successfully with 24 prompts and an unwatermarked control.
- BiMark still had the strongest extraction at 50 and 100 tokens and tied MPAC-1.5 at 200 tokens, but self-perplexity was worse than MPAC-1.5 at all three lengths.
- Rechecked the released generation script and found the experiment default uses BiMark `prob_delta=0.2` with 20 partitions, while the wrapper had been using `delta=1.0` with 10 partitions.
- Updated the method defaults to match the released hyperparameter regime and will rerun before deciding whether the multi-length setting supports `core_claim_plus`.

### [2026-05-27 20:57] - core_claim
- Job `d1557fc9-ea4` completed successfully with the paper-aligned BiMark defaults.
- The run still used only 12 prompts because the tracked prompt file contained 12 records; BiMark extraction remained high at 96.875%, 98.958%, and 100.000% for 50, 100, and 200 tokens.
- Paper-aligned `delta=0.2` reduced BiMark perplexity relative to the earlier stronger setting, but the quality constraint was still not consistently better than MPAC-1.5 on the 12-prompt sample.
- Expanded the tracked prompt set to 24 records and will rerun the same sweep so the intended 24-prompt comparison is actually measured.

### [2026-05-27 21:42] - core_claim
- Job `198cc84d-5e7` generated all 24-prompt artifacts for 50, 100, and 200 token settings, but the GPU test run was preempted once and then killed with exit code `-9` while scoring.
- The failure occurred after writing only the auxiliary no-watermark control; official `scoring/scores.json` still contained the previous 12-prompt scores.
- Reordered `scripts/reproduce.sh` so official benchmark scores are written before control diagnostics, cached the perplexity model inside the evaluator, and prepared an evaluation-only job over the existing 24-prompt artifacts.

### [2026-05-27 21:48] - core_claim
- Job `16fb6af4-82f` completed successfully and wrote the final 24-prompt `scoring/scores.json`.
- BiMark achieved 93.229%, 97.396%, and 100.000% clean 8-bit extraction at 50, 100, and 200 generated tokens, respectively.
- BiMark beat MPAC-1.5 on extraction at 50 and 100 tokens and tied at 200 tokens; self-perplexity remained higher than MPAC-1.5 on this reduced Qwen-based setup, so this remains `core_claim` rather than `core_claim_plus`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 1.5h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 59m | **GPU**: 1.9h
- **Jobs**: 13 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 3.0h
- **Jobs**: 15 total (11 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 15 total (11 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 15 total (11 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.2h
- **Jobs**: 16 total (12 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 16 total (12 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 16 total (12 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 16 total (12 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 1.9h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
