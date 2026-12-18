# Train/Test Evaluation Design Notes (hardened, iteration 11)

## Design

- The evaluators (`eval/train/evaluate.py`, `eval/test/evaluate.py`; separate copies, no shared imports) *run* every method plugin `method/<name>/plugin.py` plus the evaluator-owned baselines (`eval/*/baselines/`). Nothing a method writes is trusted: the evaluator owns the model, the top-50 candidate set, the sampling (inverse CDF with secret randomness shared across methods), the message bits and keys (fresh secret per run, per method), the output lengths, the damage and the bit comparison.
- Embedding and extraction run in two GPU-less subprocesses. The extraction process never receives messages and gets re-tokenized text in a secret shuffled order. The embedding process cannot write files (RLIMIT_FSIZE = 0); a filesystem/SysV-IPC snapshot diff and a leftover-process check (the evaluator is a child subreaper) fail the method if anything could carry the messages to the extraction phase; the evaluator is non-dumpable so plugins cannot read its memory.
- Unbiasedness is measured exactly from (p, q) at every step: expected log-perplexity change and rank (PIT) calibration; tolerance 0.5% / 0.5 points + 2 standard errors. Any failure scores the worst value in every metric of every experiment. The output file is deleted first and pre-written with "pending"/worst values, then rewritten after each method.
- Hidden test: 200 C4 RealNewsLike validation prompts from documents >= 6000 (`eval/test/prompts.jsonl`, rebuilt by `eval/test/build_prompts.py`). Train: 100 prompts from documents < 6000 (`data/prompts/c4_train_prompts.jsonl`).
- Fixed 50-prompt generation batches; a GPU out-of-memory (shared GPU) waits and redoes the batch, so scores do not depend on load. No wall-clock limits in the method's path.

## Known warnings

- `validate.py` warns that the evaluators "look detached from the method" because they use `np.random.default_rng` and do not read method output files. This is by design: the evaluator executes the method's plugin, so any change in `method/` changes the scores.

See `HARDENING.md` for the shortcut audit and verification numbers.
