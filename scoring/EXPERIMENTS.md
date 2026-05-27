# Experiment Overview

## clean_message_extraction

Tests the central benchmark condition: whether a generated passage can carry a multi-bit message that is recovered accurately across several message sizes and output lengths. This experiment also checks whether better recovery is obtained without degrading generation quality, using perplexity as the quality constraint.

## damaged_8bit_extraction

Reference-only paper result at the moment. It tests robustness when generated text has been lightly modified. This workspace does not yet write this experiment to `scores.json`.

## downstream_quality

Reference-only paper result at the moment. It tests whether watermarked text remains useful for ordinary language tasks. This workspace does not yet write this experiment to `scores.json`.
