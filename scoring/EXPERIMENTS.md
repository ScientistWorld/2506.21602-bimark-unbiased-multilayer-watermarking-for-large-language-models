# Experiment Overview

## clean_message_extraction

Tests the central benchmark condition: whether a generated passage can carry a multi-bit message that is recovered accurately across several message sizes and output lengths. This experiment also checks whether better recovery is obtained without degrading generation quality, using perplexity as the quality constraint.

The active score file covers 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens. The reproduced setup uses a smaller local open model and a lightweight prompt set, so the values should be interpreted as a scaled benchmark surface rather than a claim of exact numeric parity with the original publication.

The active `scores.json` compares all generated artifacts that follow the benchmark output contract. `control_scores.json` separately reports the same extraction test on unwatermarked generations as a diagnostic sanity check; those control numbers should stay near chance and are not an optimization target.

## damaged_8bit_extraction

Tests robustness when generated text has been lightly modified before extraction. The original paper uses semantic synonym substitution; this packaged evaluator uses a deterministic token-level corruption proxy so the benchmark remains offline, reproducible, and independent of extra model downloads. The metric names mirror the paper's damage ratios and text lengths.

## downstream_quality

Reference-only result at the moment. It tests whether watermarked text remains useful for ordinary language tasks. This workspace does not yet write this experiment to `scores.json`.
