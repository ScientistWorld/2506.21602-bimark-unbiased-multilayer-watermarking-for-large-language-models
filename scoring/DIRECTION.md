# Research Direction

## Research Problem

This benchmark is about multi-bit watermarking for LLM-generated text. The core question is whether generated text can carry recoverable provenance messages while preserving text quality and allowing extraction without access to the source model.

## Core Contribution

The paper's contribution is an inference-time watermarking design that balances message capacity, extraction reliability, and quality preservation. Future work should improve that same balance: recover more bits, recover them from shorter or damaged text, or reduce quality cost under the same detection and resource assumptions.

## Approach Scope

Scientists should work within inference-time text watermarking for autoregressive LLM generation. They may change the watermark signal design, keying strategy, message allocation, decoding/statistical extraction rule, robustness strategy, or sampling-time probability adjustments, as long as the method still embeds recoverable messages during generation and can extract them from text without model access.

## Out of Bounds

- Replacing watermarking with a separate provenance classifier or detector trained on benchmark outputs.
- Using post-hoc paraphrasing, rewriting, or editing as the primary embedding mechanism.
- Requiring access to the generating model's logits, hidden states, or parameters at extraction time.
- Improving scores by switching to larger generation models, extra datasets, or different task benchmarks.
- Optimizing only extraction rate while ignoring quality constraints such as perplexity and downstream task performance.
