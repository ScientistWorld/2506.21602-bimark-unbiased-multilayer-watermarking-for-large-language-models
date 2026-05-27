# Evaluation

## Metrics

- **Message extraction rate:** percentage of embedded bits correctly recovered from generated text. Higher is better.
- **Perplexity:** oracle-model perplexity of generated text, used as a generation-quality proxy. Lower is better.
- **Damaged-text extraction rate:** message extraction rate after synonym substitution damage. Higher is better.
- **Downstream task quality:** BERTScore-F1 and ROUGE-1 for summarization, and BERTScore-F1 and BLEU for translation. Higher is better.

## Baselines and Targets

The main multi-bit baseline is MPAC with two watermark strengths, reported as MPAC (1) and MPAC (1.5). Quality preservation is compared against no watermark and watermarking baselines including Soft Red List, Gumbel Sampling, gamma-Reweight, DiPmark, and SynthID. Paper target values are stored in `scoring/reference.json` from Tables 2-4.

## Evaluation Protocol

For clean multi-bit watermarking, evaluate generated text at 8-, 16-, and 32-bit message lengths and 50, 100, 200, and 300 token output lengths. Report extraction rate and perplexity for every condition. For damaged-text robustness, evaluate 8-bit messages after synonym substitution damage at ratios 0.1, 0.2, and 0.3 over output lengths from 25 to 300 tokens. For task-quality preservation, evaluate summarization and translation outputs using the task metrics reported by the paper. All methods should use the same prompts, output lengths, tokenizer, random seeds where applicable, and evaluation preprocessing.
