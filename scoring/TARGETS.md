# Evaluation Targets

## Primary: clean_message_extraction

Tests whether a system can recover multi-bit messages from clean generated text across short and medium output lengths.

- **Metric:** message extraction rate for each bit-length and output-length condition; higher is better.
- **Constraint metric:** perplexity for the same generated text; lower is better.
- **How to run:** generate watermarked text for 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 tokens, then evaluate bit recovery and oracle perplexity.

## Primary: damaged_8bit_extraction

Tests whether 8-bit messages remain recoverable when generated text is lightly edited by synonym substitution.

- **Metric:** damaged-text message extraction rate for each substitution ratio and output length; higher is better.
- **How to run:** apply the paper's synonym-substitution damage levels to generated text and evaluate extraction rate at lengths 25, 50, 100, 150, 200, 250, and 300.

## Constraint: downstream_quality

Tests whether watermarking preserves the usefulness of generated text on downstream language tasks.

- **Metric:** summarization BERTScore-F1, summarization ROUGE-1, translation BERTScore-F1, and translation BLEU; higher is better.
- **How to run:** evaluate watermarked outputs on the paper's summarization and translation benchmarks using the same metric implementations and preprocessing for all methods.
