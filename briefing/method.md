# Paper's Method

## Key Contribution

BiMark is an inference-time multi-bit LLM watermarking framework designed to jointly support text quality preservation, model-agnostic detection, and message extraction.

## Approach

The method modifies token sampling during generation. It partitions the vocabulary using secret-key pseudorandom functions, uses fair bit flips to make the reweighting unbiased in expectation, applies multiple independent reweighting layers to strengthen the detectable signal, and encodes message bits with an XOR-style position-allocation scheme. During detection, the system reconstructs the same keyed token partitions from the observed text and recovers each message bit by accumulating votes.

## Main Claims

The primary claim is that BiMark improves multi-bit message extraction, especially for short outputs and longer messages, without the quality degradation seen in prior multi-bit watermarking. Secondary claims are that the watermark remains more recoverable after synonym-substitution damage and that downstream summarization and translation performance stays comparable to unwatermarked text and quality-preserving watermark baselines.
