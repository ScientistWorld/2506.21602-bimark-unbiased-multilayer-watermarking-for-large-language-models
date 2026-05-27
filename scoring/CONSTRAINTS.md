# Scientist Constraints

## Model and Generation Setting

Use the same base generation and evaluation setup as the benchmark: Llama3-8B for the multi-bit generation experiments, temperature 1.0, top-50 sampling, and a 2-token sliding context window for keyed pseudorandom operations. Do not switch to a larger or instruction-tuned model to improve extraction or quality scores.

## Data

Use C4-RealNewslike prompts for message extraction experiments. Use CNN/DailyMail for summarization quality and WMT'16 En-Ro for translation quality. Do not add external prompt corpora, task data, or human-labeled examples beyond the benchmark data.

## Evaluation

Keep the reported output lengths, message lengths, synonym-substitution damage ratios, and metric definitions fixed. Perplexity should be computed with the same oracle-model setup used by the benchmark, and downstream metrics should use the same preprocessing across all methods.

## Problem Formulation

The submitted system must remain an inference-time text watermarking method that embeds recoverable messages into generated text and supports extraction from text alone under the benchmark key assumptions. Methods that rely on post-hoc rewriting after generation, external classifiers trained on test outputs, or access to the generating model during detection are out of scope.

## Compliance Checklist

- [ ] Uses Llama3-8B, temperature 1.0, and top-50 sampling for multi-bit generation experiments.
- [ ] Uses only C4-RealNewslike, CNN/DailyMail, and WMT'16 En-Ro benchmark data.
- [ ] Does not train or tune on evaluation outputs.
- [ ] Reports every message length, output length, and damage ratio required by `TARGETS.md`.
- [ ] Uses the same perplexity and downstream metric preprocessing for all compared methods.
- [ ] Detection/extraction does not require access to the generating model.
