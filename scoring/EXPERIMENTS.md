# Experiment Overview

## clean_message_extraction

Tests the central benchmark condition: whether a generated passage can carry a multi-bit message that is recovered accurately across several message sizes and output lengths. This experiment also checks whether better recovery is obtained without degrading generation quality, using perplexity as the quality constraint.

## damaged_8bit_extraction

Tests robustness when generated text has been lightly modified. The purpose is to measure whether the embedded message remains recoverable after synonym-substitution damage, rather than only under exact, untouched generation.

## downstream_quality

Tests whether watermarked text remains useful for ordinary language tasks. This experiment measures summarization and translation quality so that a method cannot score well by embedding messages in a way that harms the generated text's task performance.
