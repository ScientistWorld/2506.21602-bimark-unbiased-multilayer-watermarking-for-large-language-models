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
