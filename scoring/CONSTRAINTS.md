# Scientist Constraints

## Model and Generation Setting

Use the same base generation and evaluation setup as this reusable benchmark: the cached Qwen2.5-1.5B-Instruct model, temperature 1.0, top-50 sampling, and the artifact metadata needed by the public extractor. Do not switch to a larger model to improve extraction or quality scores.

## Data

Use the tracked news-style prompt set in `data/prompts/news_prompts.jsonl` for the active clean extraction experiment. If extending to the reference-only secondary tasks, use the same documented datasets for all compared methods. Do not add external prompt corpora, task data, or human-labeled examples beyond the benchmark data.

## Evaluation

Keep the active output lengths, message lengths, and metric definitions fixed. Perplexity should be computed with the same artifact-model setup used by this benchmark, and any future downstream metrics should use the same preprocessing across all methods.

## Problem Formulation

The submitted system must remain an inference-time text watermarking method that embeds recoverable messages into generated text and supports extraction from text alone under the benchmark key assumptions. Methods that rely on post-hoc rewriting after generation, external classifiers trained on test outputs, or access to the generating model during detection are out of scope.

## Compliance Checklist

- [ ] Uses Qwen2.5-1.5B-Instruct, temperature 1.0, and top-50 sampling for active multi-bit generation experiments.
- [ ] Uses only the tracked prompt set for active clean extraction, unless deliberately extending the benchmark to documented larger datasets for all methods.
- [ ] Does not train or tune on evaluation outputs.
- [ ] Reports every message length and output length required by `TARGETS.md`.
- [ ] Uses the same perplexity and downstream metric preprocessing for all compared methods.
- [ ] Detection/extraction does not require access to the generating model.
