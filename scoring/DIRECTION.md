# Research Direction

## Research Problem

Multi-bit watermarking for LLM-generated text: carry recoverable provenance messages in generated text while leaving the model's output distribution unbiased, with extraction from text and key alone.

## Core Contribution

The paper's contribution is an inference-time design that raises message capacity and extraction reliability (short texts, long messages, damaged texts) while keeping each step's distribution unbiased. Future work should improve that same balance: recover more bits from shorter or damaged text under the same unbiasedness requirement and the same detection assumptions.

## Approach Scope

Within inference-time watermarking of autoregressive generation: the keyed signal design, vocabulary partitioning, message allocation, reweighting rule, context handling, and the statistical extraction rule may all change, as long as every step's distribution stays unbiased over keys and extraction needs only the key and the text.

## Out of Bounds

- Biased reweighting (trading distribution shift for extraction), post-hoc rewriting, or separate classifiers trained on outputs.
- Model access at extraction time, or any channel that carries messages from embedding to extraction other than the generated text.
- Changing the model, candidate set, sampling, lengths, damage or prompts.
