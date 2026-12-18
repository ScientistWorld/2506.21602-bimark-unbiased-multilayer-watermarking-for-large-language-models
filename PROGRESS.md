# Progress

## What Works

- Paper analysis and briefing/scoring files are drafted.
- Implemented BiMark's actual inference-time algorithm in `method/bimark/`: balanced vocabulary bipartitions, context-keyed pseudorandom masks, XOR message encoding, multilayer unbiased reweighting, and repeated-context skipping.
- Implemented the MPAC position-allocation baseline for comparison.
- Added an evaluator in `eval/` that reads generated artifacts and recomputes message extraction without importing `method/`.
- Added an offline prompt set and scripts for method, baseline, evaluation, download, and end-to-end reproduction.
- Continuing-agent audit confirmed the current implementation is not a surrogate: the paper's sampling-time computational steps are visible in the code, and the evaluator scores generated artifacts rather than copying paper values.
- The reproduction scripts now accept configurable message bit strings and can run the clean extraction matrix for 8-, 16-, and 32-bit messages.
- Continuing-agent audit also found two issues in the previous `core_claim_plus` package: MPAC had inherited BiMark's repeated-context skip rule, and the evaluator decoded unknown future methods as if they were BiMark-compatible. Both are now fixed before the next rerun.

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
- Job `26a96af8-4fe` completed successfully after the MPAC fix.
- Fixed three-way run, 12 prompts x 100 generated tokens:
  - BiMark: `rate_8bit_100 = 97.9167`, `ppl_8bit_100 = 8.8044`
  - MPAC-1.0: `rate_8bit_100 = 87.5000`, `ppl_8bit_100 = 7.5840`
  - MPAC-1.5: `rate_8bit_100 = 92.7083`, `ppl_8bit_100 = 9.1342`
- This reaches `core_claim`: BiMark recovers messages more accurately than the stronger MPAC-1.5 baseline while also avoiding that baseline's quality degradation under the self-perplexity constraint.
- Job `cde8bcc4-56c` completed successfully in about 11 minutes.
- Multi-length run, 12 prompts with 8-bit messages:
  - 50 tokens: BiMark `96.8750` extraction / `12.4563` PPL; MPAC-1.5 `80.2083` extraction / `8.3878` PPL.
  - 100 tokens: BiMark `97.9167` extraction / `8.8044` PPL; MPAC-1.5 `92.7083` extraction / `9.1342` PPL.
  - 200 tokens: BiMark `100.0000` extraction / `11.2454` PPL; MPAC-1.5 `94.7917` extraction / `6.8350` PPL.
- BiMark's extraction advantage holds across all tested output lengths. The self-perplexity constraint is noisy and only favorable at 100 tokens, so the next job adds an unwatermarked control and 24 prompts before upgrading to `core_claim_plus`.
- Job `594213d7-f32` completed successfully with 24 prompts and an unwatermarked control.
- 24-prompt multi-length run:
  - 50 tokens: no watermark `41.6667` extraction / `6.2259` PPL; MPAC-1.5 `83.3333` / `9.3142`; BiMark `98.9583` / `11.6720`.
  - 100 tokens: no watermark `39.5833` extraction / `7.0130` PPL; MPAC-1.5 `93.7500` / `8.3345`; BiMark `98.9583` / `8.9310`.
  - 200 tokens: no watermark `47.9167` extraction / `6.4289` PPL; MPAC-1.5 `100.0000` / `7.3128`; BiMark `100.0000` / `10.6789`.
- This run validates high extraction but not the paper's quality-preservation claim. I traced the mismatch to hyperparameters: the released generation script uses `prob_delta=0.2` and 20 partitions, while the wrapper used `delta=1.0` and 10 partitions. The next run uses the paper-aligned setting.
- Job `d1557fc9-ea4` completed successfully with paper-aligned BiMark defaults.
- The run still used 12 prompts because the prompt file only contained 12 records despite `NUM_PROMPTS=24`.
- Paper-aligned 12-prompt result:
  - 50 tokens: no watermark `50.0000` extraction / `7.5461` PPL; MPAC-1.5 `80.2083` / `8.3878`; BiMark `96.8750` / `10.3955`.
  - 100 tokens: no watermark `50.0000` extraction / `7.3599` PPL; MPAC-1.5 `92.7083` / `9.1342`; BiMark `98.9583` / `9.0611`.
  - 200 tokens: no watermark `44.7917` extraction / `6.4550` PPL; MPAC-1.5 `94.7917` / `6.8350`; BiMark `100.0000` / `9.7062`.
- The lower BiMark delta improved quality versus the earlier stronger perturbation but did not consistently beat MPAC-1.5 on self-perplexity. The prompt set has now been expanded to 24 records for the next run.
- Job `198cc84d-5e7` was killed with exit code `-9` after a test-node preemption and orphaned Ray actor. It generated all 24-prompt artifacts for no watermark, MPAC-1.0, MPAC-1.5, and BiMark across 50/100/200 tokens, but wrote only the auxiliary no-watermark control before termination.
- To make the scoring stage robust, official method evaluation now runs before the no-watermark diagnostic control, and the evaluator caches the loaded perplexity model across input directories.
- Job `16fb6af4-82f` completed successfully and validated the 24-prompt score file.
- Final active clean extraction scores:
  - 50 tokens: no watermark `46.3542` extraction / `7.1390` PPL; MPAC-1.5 `84.3750` / `8.2391`; BiMark `93.2292` / `8.8426`.
  - 100 tokens: no watermark `45.8333` extraction / `6.3734` PPL; MPAC-1.5 `93.2292` / `7.8277`; BiMark `97.3958` / `8.4749`.
  - 200 tokens: no watermark `44.7917` extraction / `6.6122` PPL; MPAC-1.5 `100.0000` / `7.0612`; BiMark `100.0000` / `8.8455`.
- These results preserve `core_claim`: BiMark's actual algorithm reliably embeds recoverable multi-bit messages and improves clean extraction over MPAC-1.5 at shorter lengths while staying far above the unwatermarked control. The reduced setup does not support a stronger quality-preservation milestone because BiMark self-perplexity is higher than MPAC-1.5 in the final 24-prompt sweep.
- Job `384b58e0-753` completed successfully with the expanded clean extraction matrix for 8-, 16-, and 32-bit messages.
- 24-prompt expanded clean extraction scores:
  - 8-bit, 50/100/200 tokens: BiMark `92.7083` / `98.4375` / `98.9583`; MPAC-1.5 `81.7708` / `92.7083` / `96.3542`; no watermark `47.3958` / `46.3542` / `47.9167`.
  - 16-bit, 50/100/200 tokens: BiMark `80.2083` / `91.9271` / `97.9167`; MPAC-1.5 `73.9583` / `82.8125` / `90.1042`; no watermark `40.6250` / `45.0521` / `52.8646`.
  - 32-bit, 50/100/200 tokens: BiMark `63.1510` / `78.6458` / `89.9740`; MPAC-1.5 `54.8177` / `71.3542` / `79.9479`; no watermark `32.9427` / `37.3698` / `46.6146`.
- These results support `core_claim_plus`: the actual BiMark algorithm remains ahead of the MPAC-1.5 baseline on longer payloads and stays far above no-watermark control. Quality remains a documented reduced-setup limitation because self-perplexity is model- and sample-dependent here.
- The next job is configured to generate the missing 300-token clean extraction setting and evaluate all available 50/100/200/300-token artifacts together.
- Job `051ed082-ad0` completed successfully and validated the combined 50/100/200/300-token score file.
- Final active clean extraction grid:
  - 8-bit, 50/100/200/300 tokens: BiMark `92.7083` / `98.4375` / `98.9583` / `100.0000`; MPAC-1.5 `81.7708` / `92.7083` / `96.3542` / `97.9167`; no watermark `47.3958` / `46.3542` / `47.9167` / `51.5625`.
  - 16-bit, 50/100/200/300 tokens: BiMark `80.2083` / `91.9271` / `97.9167` / `96.6146`; MPAC-1.5 `73.9583` / `82.8125` / `90.1042` / `92.9688`; no watermark `40.6250` / `45.0521` / `52.8646` / `46.6146`.
  - 32-bit, 50/100/200/300 tokens: BiMark `63.1510` / `78.6458` / `89.9740` / `93.7500`; MPAC-1.5 `54.8177` / `71.3542` / `79.9479` / `88.1510`; no watermark `32.9427` / `37.3698` / `46.6146` / `45.9635`.
- This completes the scaled reproduction of the paper's clean extraction table. It does not move beyond `core_claim_plus` because damaged-text robustness and downstream task quality are still reference-only.
- Continuation audit reset the live milestone to `core_claim` pending a corrected rerun. Fixes made after that audit:
  - MPAC generation and extraction now score every eligible context, matching the baseline's direct position-allocation voting instead of BiMark's repeated-prefix skip rule.
  - The evaluator now handles unknown methods only through artifact-level `decoded_bits`/`predicted_bits` fields, so future methods are not silently evaluated with BiMark's detector.
  - `scripts/run.sh` now regenerates all scored output lengths by default instead of generating only 300-token artifacts while evaluating 50/100/200/300-token folders.
  - BiMark script defaults now match the paper-stated main clean-extraction setting: base scaling factor `delta=1.0` and `d=10` vocabulary partitions.
- The next submitted job reruns the full active clean extraction grid from scratch after these fixes.
- Job `926a6776-b19` was killed by the scheduler after the 3600-second timeout, with no Python traceback or data error. It completed all corrected 8-bit artifacts and all corrected 16-bit artifacts except the final BiMark 300-token output, then stopped before reaching the corrected 32-bit grid.
- The next job is a resume run: regenerate `outputs/bimark_16bit_len300`, regenerate all 32-bit method/control artifacts to replace stale pre-fix folders, then evaluate the complete active grid.
- Continuation audit found that the existing `*_32bit_len*` folders were stale and mislabeled: their artifact rows still contained 8-bit messages because the resume script set `MESSAGE` as an unexported shell variable before calling child scripts. `scripts/run.sh` now passes the 32-bit message explicitly to every 32-bit generation command before the next submission.
- Job `2d21af2f-256` regenerated the missing 16-bit artifact and all 32-bit control, MPAC, and BiMark artifacts, verified message lengths, and wrote the corrected full-grid `scoring/scores.json`.
- Corrected full-grid clean extraction scores:
  - 8-bit, 50/100/200/300 tokens: BiMark `96.8750` / `98.4375` / `100.0000` / `100.0000`; MPAC-1.5 `81.7708` / `96.8750` / `98.9583` / `100.0000`.
  - 16-bit, 50/100/200/300 tokens: BiMark `86.1979` / `96.3542` / `98.9583` / `99.7396`; MPAC-1.5 `73.1771` / `83.3333` / `89.0625` / `92.9688`.
  - 32-bit, 50/100/200/300 tokens: BiMark `63.5417` / `81.9010` / `95.5729` / `98.0469`; MPAC-1.5 `56.7708` / `69.1406` / `82.1615` / `89.0625`.
- The job exited with code 1 only after official scoring, when the no-watermark diagnostic control hit an evaluator allowlist for unknown methods. The evaluator now treats `no_watermark` as an explicit diagnostic control decoded by the same public extraction rule, while preserving the artifact-field requirement for truly unknown future methods.
- The next submitted job is evaluation-only: it rechecks artifact message lengths, rewrites `scores.json`, writes `control_scores.json`, and validates against the reference file.
- Job `25535d11-578` completed that evaluation-only verification with exit code 0.
- Final verified artifacts and scores after the continuation audit:
  - `scripts/run.sh` checked every scored artifact for the expected 8-, 16-, or 32-bit message length.
  - `scoring/scores.json` contains MPAC-1.0, MPAC-1.5, and BiMark for the full active clean-extraction grid.
  - `scoring/control_scores.json` contains the unwatermarked diagnostic control, with extraction rates near chance: 8-bit `38.5417` / `50.5208` / `47.9167` / `42.1875`, 16-bit `43.7500` / `42.9688` / `44.2708` / `50.5208`, and 32-bit `32.4219` / `38.8021` / `41.6667` / `43.7500` at 50/100/200/300 tokens.
  - `python validate.py --compare` passed. The remaining validator warning is a static false positive: the evaluator recomputes the public detector from method output artifacts and does not import `method/`.
- This restores `core_claim_plus` for the corrected package. The active table shows BiMark above MPAC-1.5 on clean extraction for every 16-bit and 32-bit setting and nearly saturated for 8-bit settings, while the no-watermark control stays near chance.
- Packaging audit on 2026-05-28 found and fixed final cleanup issues:
  - `scripts/run.sh` now creates a compact canonical reproduction set if no generated artifacts exist, then runs the visible-train and held-out-test evaluators.
  - `scoring/scores.json` now includes the full active clean-extraction metric surface: extraction rate, resolved-bit rate, unresolved-bit fraction, bottom-quartile rate, and perplexity for every scored condition.
  - Tracked scheduler `jobs/` artifacts were removed from git tracking; `jobs/` remains ignored.
  - The archived official scripts no longer set `CUDA_VISIBLE_DEVICES`, and `method/official/README.md` marks them as reference-only.
  - `bash -n`, `py_compile`, and `python validate.py --compare` all passed after these packaging fixes.
- Added a reusable damaged-text robustness evaluator for the 8-bit Table 3 surface:
  - `eval/bimark_evaluator.py` can now write `damaged_8bit_extraction` from existing method artifacts without importing `method/`.
  - The evaluator reuses 8-bit clean generations at 50/100/200/300 tokens to score damaged prefixes at 25/50/100/150/200/250/300 tokens and 10%/20%/30% damage ratios.
  - `scripts/run.sh` is configured as a CPU evaluation job that writes `scoring/damaged_scores.json`, merges it into `scoring/scores.json`, and validates the combined score file.
- Final verification populated the damaged-text robustness experiment in `scoring/scores.json` and re-ran `python validate.py --compare`.
- Damaged-text proxy scores for BiMark are near chance to modest:
  - 10% damage at 25/50/100/150/200/250/300 tokens: `44.2708` / `36.9792` / `47.9167` / `48.4375` / `47.9167` / `45.6522` / `45.1087`.
  - 20% damage: `51.0417` / `44.7917` / `45.8333` / `50.5208` / `45.8333` / `44.0217` / `50.0000`.
  - 30% damage: `45.8333` / `44.7917` / `39.0625` / `46.3542` / `52.6042` / `49.4565` / `54.8913`.

## Remaining

- Add downstream task quality if pursuing milestones above `core_claim_plus`.
- Improve the damaged-text robustness setup if pursuing secondary claims; the current offline proxy is included as a benchmark surface but does not reproduce the paper's damaged-text robustness claim.

## Issues

- The paper used Llama3-8B for generation and Gemma-9B as an oracle perplexity model. Those exact models are not present locally and may be gated/heavy, so this reproduction uses a cached open Qwen2.5-1.5B-Instruct model and generated-token self-perplexity for the quality constraint.
- The damaged-text evaluator uses an offline token-substitution proxy rather than the paper's exact BERT + WordNet synonym substitution pipeline. This keeps the gym self-contained but should not be interpreted as exact numeric parity with the paper's Table 3.
- Downstream task quality remains documented as a future extension rather than an active scoring target.
- Earlier active scores generated before the MPAC no-skip baseline fix are superseded by the verified `25535d11-578` outputs.
- The corrected full-grid run was split across jobs because the scheduler killed the first full-grid job at its 1-hour limit. The resumed artifacts were verified by message length before scoring.

## Deviations from Paper

This reproduction preserves the paper's watermarking algorithm but scales the resources and benchmark data to fit the available offline compute budget.

- Generation model: the paper used Llama3-8B; this workspace uses Qwen2.5-1.5B-Instruct because it is openly downloadable and fits the available budget. The watermarking algorithm is unchanged.
- Prompt data: the paper used C4-RealNewsLike; this workspace uses a small tracked news-style prompt set for the active clean extraction grid. The prompt substitution is documented in the scoring files and keeps the task non-trivial because the no-watermark control remains near chance.
- Quality oracle: the paper used Gemma-9B perplexity; this workspace computes generated-token perplexity with the artifact model to keep evaluation lightweight and offline.
- Damaged-text attack: the paper used BERT + WordNet synonym substitution; this workspace uses deterministic token-level substitution at the same ratios and prefix lengths so the robustness target is offline, reproducible, and method-agnostic.
- BiMark hyperparameters: the active rerun uses the paper-stated main clean-extraction setting, base scaling factor `delta=1.0` and `d=10` layers. Earlier exploratory runs using `delta=0.2` and 20 partitions followed the released generation script defaults and are no longer the active target.

## Iteration 11 (hardening, 2026-12-18)

- Replaced the artifact-based evaluation with evaluators that run every `method/<name>/plugin.py` (plus evaluator-owned baselines) on secret messages and keys, sample tokens themselves, and enforce an exact per-step unbiasedness constraint. New hidden test of 200 held-out C4 prompts; new public train of 100 prompts.
- Verification jobs `af0ffeab-be4` (GPU) and `9a0f5089-861` (CPU rescore): reference passes (perplexity shift +0.14%), MPAC fails the constraint, single-layer ablation −120 rank points, better decoder +9 (noise SD 1.3), all shortcuts and side-channel probes fail or score at chance. Details in `HARDENING.md`.

