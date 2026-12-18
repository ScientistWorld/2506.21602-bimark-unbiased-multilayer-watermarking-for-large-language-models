# Evaluation Targets

## clean_message_extraction (weight 0.65)

- **Benefit metrics:** `rate_{8,16,32}bit_{50,100,200,300}` — percentage of message bits recovered from the first N generated tokens; higher is better (coefficient 1.0 each).
- **Constraint metrics:** `ppl_shift_pct` (|expected change of log-perplexity| in % of perplexity) and `rank_bias_pct` (calibration error of sampled-token quantiles, in points); lower is better (coefficient 0.2 each). Hard limit: 0.5% / 0.5 points plus 2 standard errors; beyond it the run is scored as failed.
- **Primary metric:** `rate_8bit_50`.
- **Paper surface:** Table 2 (same message and output lengths). Paper perplexities are kept in `reference.json` under `_paper_ppl` for context only.

## damaged_8bit_extraction (weight 0.35)

- **Benefit metrics:** `rate_damage{0_1,0_2,0_3}_len{25,50,100,150,200,250,300}` — percentage of 8-bit message bits recovered after the given fraction of tokens is substituted; higher is better (coefficient 1.0 each).
- **Constraint:** the same unbiasedness check as above (a failing run gets worst values here too); damage construction, ratios and lengths are fixed by the evaluator.
- **Primary metric:** `rate_damage0_1_len100`.
- **Paper surface:** Table 3 (synonym substitution; the gym uses token substitution).

## How to run

`bash scripts/evaluate_train.sh` (public prompts) runs every `method/<name>/plugin.py` plus the evaluator's baselines and writes `scoring/scores_train.json`; the hidden test (`scripts/evaluate_test.sh`, no arguments) does the same on held-out prompts. Interface: `briefing/evaluation.md`.

## Not scored

Paper Table 4 (summarization/translation quality) is kept in `reference.json` under `_paper_downstream_quality` for context; the unbiasedness constraint measures distribution preservation directly instead.
