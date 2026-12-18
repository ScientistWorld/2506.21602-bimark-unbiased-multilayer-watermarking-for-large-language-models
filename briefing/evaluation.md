# Evaluation

## What is measured

- **Message extraction rate** (higher is better): percentage of embedded message bits recovered from generated text, from the text alone plus the secret key.
- **Damaged-text extraction rate** (higher is better): the same after a fixed fraction of the tokens has been substituted.
- **Unbiasedness constraint** (lower is better, with a pass/fail limit): how much the watermark changes the language model's next-token distribution, measured exactly at every generation step as (a) the change in expected log-perplexity, reported as a percentage of perplexity, and (b) the calibration error of where sampled tokens fall in the model's own cumulative distribution.

## Protocol (fixed by `eval/`)

- Model: Qwen2.5-1.5B-Instruct, no chat template, prompts are news-article openings (C4 RealNewsLike). Next-token candidates are the model's top-50 tokens at temperature 1 (special tokens excluded); every generation is exactly 300 tokens.
- Messages: 8-, 16- and 32-bit, drawn uniformly at random from a secret created fresh at every evaluation run, together with the secret key handed to the method. Scored on the first 50/100/200/300 generated tokens.
- Damage: 8-bit messages, 10/20/30% of the tokens of each prefix (25-300 tokens) replaced by other tokens of the same text.
- The evaluator samples every token itself (inverse-CDF with secret randomness that is shared by all methods), so a method shapes *distributions*, never picks samples.
- Hidden test: 200 held-out prompts. Public train: 100 prompts from disjoint documents (`data/prompts/c4_train_prompts.jsonl`), same protocol.
- Baselines run by the evaluator: MPAC with delta 1.0 and 1.5 and a single-layer bit-flip reweighting; an unwatermarked control is reported in diagnostics only.

## Pass/fail rules

- A run fails the unbiasedness constraint when |perplexity change| > 0.5% + 2 standard errors or the calibration error > 0.5 points + 2 standard errors (standard errors over generated sequences, so an exactly unbiased method passes with overwhelming probability).
- A failed run (constraint violated, crash, invalid distribution, malformed decode, files written or processes left behind while the messages were known) gets the worst value in every scored metric: 0 for rates, 100 for the two constraint metrics.

## Method interface

A method is a directory `method/<name>/` with a `plugin.py` exposing

```python
def build(key: int, message_len: int, vocab_size: int) -> Watermark

class Watermark:
    def new_batch(self, messages: list[str], prompt_ids: list[list[int]]) -> Embedder
    def extract(self, token_ids: list[int]) -> str          # message_len chars of '0'/'1'

class Embedder:
    def reweight(self, contexts: list[list[int]],            # prompt + generated ids so far, per row
                 cand_ids: np.ndarray,                       # (B, 50) int64, model's top-50, descending prob
                 cand_probs: np.ndarray) -> np.ndarray       # (B, 50) float64 -> new (B, 50) distribution
```

- Embedding and extraction run in two separate CPU-only processes started by the evaluator; the extraction process receives the key, the message length and token ids (decoded and re-tokenized text, shuffled across prompts and conditions), never the messages. The embedding process may not write files.
- Everything the method needs at evaluation time must already be on disk (e.g. fitted parameters inside `method/<name>/`). The evaluator has no wall-clock limit.

## Running it

- `bash scripts/evaluate.sh` (public train, all methods on disk, writes `scoring/scores.json`); `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json`.
- Development flags of `eval/train/evaluate.py`: `--only a,b`, `--plugin NAME=PATH`, `--seed S --paired` (identical messages, keys and sampling randomness for every method: use this for A/B comparisons; unpaired runs differ by a few tenths of a rate point from secret to secret), `--raw-dir DIR` (keep generations and decodes), `--rescore DIR`.
- Per-method diagnostics (constraint statistics and limits, perplexity of the generated text, extraction rates a constraint-failing method would have had) are in each scores file under `experiments.<exp>._diagnostics` and `_run.methods`.
