# Problem Definition

## Research Question

Can generated LLM text carry a recoverable multi-bit provenance message while preserving the language model's output distribution, and can that message be extracted from the text alone, without access to the generating model?

## Why It Matters

Practical AI-text provenance needs more than binary detection. A useful watermark should encode metadata such as source, time, or policy information, work on short generated passages, survive light text edits, and avoid changing what the model would have written.

## Success Criteria

A successful method recovers embedded bits at high accuracy across message lengths (8-32 bits) and output lengths (50-300 tokens) and after token substitution damage, while keeping every next-token distribution unbiased: averaged over secret keys, the watermarked distribution must equal the model's. The benchmark scores both sides: extraction rates (benefit) and the measured perplexity change and calibration error of the reweighted distributions (constraint, with a hard pass/fail limit).
