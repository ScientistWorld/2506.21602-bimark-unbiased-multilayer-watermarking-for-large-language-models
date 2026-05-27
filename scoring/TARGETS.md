# Evaluation Targets

## Active Target: clean_message_extraction

Tests whether a system can recover multi-bit messages from clean generated text across short and medium output lengths while preserving generation quality.

- **Metric:** message extraction rate for each bit-length and output-length condition; higher is better.
- **Constraint metric:** perplexity for the same generated text; lower is better.
- **Current run surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens for MPAC-1.0, MPAC-1.5, and BiMark in `scores.json`; an unwatermarked control is written separately to `scoring/control_scores.json`.
- **Full paper surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens.
- **How to run:** generate watermarked text for the selected bit-length and output-length conditions, then evaluate bit recovery and perplexity.

## Reference-Only Extensions

The paper also reports damaged-text extraction and downstream task quality. They remain in `scoring/reference.json` and `scoring/EXPERIMENTS.md` as reference-only context, but they are not active optimization targets for this packaged reproduction because this workspace does not write corresponding entries to `scoring/scores.json`.
