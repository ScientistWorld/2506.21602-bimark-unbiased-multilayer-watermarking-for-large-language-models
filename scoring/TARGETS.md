# Evaluation Targets

## Active Target: clean_message_extraction

Tests whether a system can recover multi-bit messages from clean generated text across short and medium output lengths while preserving generation quality.

- **Metric:** message extraction rate for each bit-length and output-length condition; higher is better.
- **Constraint metric:** perplexity for the same generated text; lower is better.
- **Active run surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens for every scored artifact in `scores.json`; an unwatermarked control is written separately to `scoring/control_scores.json`.
- **Original reported surface:** 8-, 16-, and 32-bit messages at 50, 100, 200, and 300 generated tokens.
- **How to run:** generate watermarked text for the selected bit-length and output-length conditions, then evaluate bit recovery and perplexity.

## Active Target: damaged_8bit_extraction

Tests whether an 8-bit message can still be recovered after generated text is lightly damaged.

- **Metric:** message extraction rate after 10%, 20%, and 30% token-level corruption at 25, 50, 100, 150, 200, 250, and 300 generated-token prefixes; higher is better.
- **Constraint metric:** the corruption ratio and prefix length are fixed by the evaluator; methods should not change the damaged-input construction to improve this score.
- **Active run surface:** the 8-bit method artifacts passed to `scripts/evaluate.sh` or, for the pending CPU job, the four canonical BiMark 8-bit folders under `outputs/`; the evaluator reuses the shortest clean generation that covers each damaged prefix length.
- **Original reported surface:** Table 3 uses 8-bit messages and BERT + WordNet synonym substitution at the same damage ratios and lengths.
- **How to run:** `scripts/evaluate.sh` writes this experiment by default; `scripts/run.sh` can score and merge only this experiment from existing artifacts.

## Reference-Only Extensions

Downstream task quality remains in `scoring/reference.json` and `scoring/EXPERIMENTS.md` as reference-only context. It is not an active optimization target for this packaged reproduction because this workspace does not write a corresponding entry to `scoring/scores.json`.
