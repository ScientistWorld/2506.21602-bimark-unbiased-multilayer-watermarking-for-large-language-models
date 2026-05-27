# Problem Definition

## Research Question

Can generated LLM text carry a recoverable multi-bit provenance message while preserving the utility and fluency of the generated text, and can that message be extracted without access to the generating model?

## Why It Matters

Practical AI-text provenance needs more than binary detection. A useful watermark should encode metadata such as source, time, or policy information, work on short generated passages, survive light text edits, and avoid harming downstream uses of the generated text.

## Success Criteria

A successful system should recover embedded bits at high accuracy across message lengths and output lengths, maintain low perplexity or comparable downstream task quality relative to unwatermarked text, and remain robust when text is lightly damaged. Evaluation should include both benefit metrics, such as extraction rate, and constraint metrics, such as perplexity and downstream task scores.
