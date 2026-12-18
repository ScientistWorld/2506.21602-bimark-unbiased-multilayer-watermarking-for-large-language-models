# Scientist Constraints

## Model and Generation Setting

The evaluator owns the language model (Qwen2.5-1.5B-Instruct), the candidate set (top-50 at temperature 1, special tokens excluded), the sampling step, the output length and the text damage. A method only reweights the 50-candidate distribution at each step and decodes bits from text. Do not try to change these settings or the sampling.

## Data

Develop on the public prompts in `data/prompts/c4_train_prompts.jsonl` (C4 RealNewsLike validation, documents 0-5999). Do not use other C4 RealNewsLike validation documents (the hidden prompts are drawn from them) or any evaluation outputs for fitting.

## Unbiasedness

Averaged over secret keys, the reweighted distribution must equal the model's at every step. The evaluator measures the expected perplexity change and the rank calibration of every step exactly; beyond 0.5% / 0.5 points (+2 standard errors) the run is scored as failed in every metric.

## Isolation

Embedding and extraction run in separate processes. Extraction may use only the secret key, the message length and the text. Writing files, leaving processes running, or any other channel between the two phases makes the run fail; reading evaluator state is out of bounds.

## Compliance Checklist

- [ ] Method is a plugin `method/<name>/plugin.py` following `briefing/evaluation.md`.
- [ ] Reweighting returns a valid distribution over the given candidates and is unbiased in expectation over keys.
- [ ] Extraction uses only key, message length and token ids (no model access, no stored messages).
- [ ] All fitted parameters are fitted on public train prompts only and stored on disk before evaluation.
