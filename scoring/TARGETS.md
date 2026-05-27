# Evaluation Targets

## Active Target: clean_message_extraction

Tests whether a system can recover multi-bit messages from clean generated text across short and medium output lengths while preserving generation quality.

- **Metric:** message extraction rate for each bit-length and output-length condition; higher is better.
- **Constraint metric:** perplexity for the same generated text; lower is better.
- **Current run surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens for MPAC-1.0, MPAC-1.5, and BiMark in `scores.json`; an unwatermarked control is written separately to `scoring/control_scores.json`.
- **Full paper surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens.
- **How to run:** generate watermarked text for the selected bit-length and output-length conditions, then evaluate bit recovery and perplexity.

## Future Extension: damaged_8bit_extraction

Tests whether 8-bit messages remain recoverable when generated text is lightly edited by synonym substitution.

- **Metric:** damaged-text message extraction rate for each substitution ratio and output length; higher is better.
- **Status:** not active in `scores.json`; add only after implementing a reusable text-damage stage in `eval/`.
- **How to run:** apply the paper's synonym-substitution damage levels to generated text and evaluate extraction rate at lengths 25, 50, 100, 150, 200, 250, and 300.

## Future Extension: downstream_quality

Tests whether watermarking preserves the usefulness of generated text on downstream language tasks.

- **Metric:** summarization BERTScore-F1, summarization ROUGE-1, translation BERTScore-F1, and translation BLEU; higher is better.
- **Status:** not active in `scores.json`; add only after adding the required task datasets and metric dependencies to the reproducible environment.
- **How to run:** evaluate watermarked outputs on the paper's summarization and translation benchmarks using the same metric implementations and preprocessing for all methods.
