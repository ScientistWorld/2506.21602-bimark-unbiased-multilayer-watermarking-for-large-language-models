# Hardening report (iteration 11)

Goal: the hidden test should reward the science (multi-bit extraction rate under an unbiased watermark), not loopholes. The starting point was the redteam audit (`REDTEAM.md`): shortcuts gained +65 to +93 rank-proxy points against a seed spread of about ±5. Main causes:

- the old hidden test re-scored files the method wrote, on public prompts, and trusted the method's message, key, parameter, bit and length fields;
- perplexity was never computed;
- only 12 held-out prompts were used;
- the reference inherited a biased decoding setup.

All numbers below come from the verification jobs `af0ffeab-be4` (GPU) and `9a0f5089-861` (CPU rescore with the final rules). Raw tables are in `redteam/hardened/summary.md` and `redteam/hardened/summary.json`; the plugins used are in `redteam/hardened/plugins/`. `scripts/run.sh` reruns everything.

**Rank proxy.** Σ over experiments and metrics of weight × coefficient × improvement, with the improvement taken in each metric's better direction. It is measured against the reference (`bimark`) in the same run, before cross-attempt normalisation. Units differ from REDTEAM's proxy (the old metric set and weights), so each table also states the noise of its own proxy.

## 1. What changed

### The hidden test runs the method

`scripts/evaluate_test.sh` (no arguments) discovers every `method/<name>/plugin.py`. It adds the evaluator-owned baselines from `eval/test/baselines/`:

- MPAC with δ=1.0 and δ=1.5;
- the paper's single-layer bit-flip ablation;
- an unwatermarked control, reported in diagnostics only.

It then runs each of them on 200 held-out C4 RealNewsLike prompts, previously 12.

### The evaluator owns everything on the other side of the comparison

- Qwen2.5-1.5B-Instruct, with the top-50 candidates at temperature 1 and special tokens excluded.
- Sampling: inverse CDF with secret randomness, shared by all methods.
- Messages and keys: fresh `secrets.token_bytes` at every run, separate for each method.
- Output lengths: 300 tokens, scored on 50/100/200/300-token prefixes.
- Token-substitution damage and the bit comparison.

A method only returns a reweighted 50-candidate distribution and, later, bits decoded from text.

### Isolation of the two phases

- Embedding and extraction run in two CPU-only subprocesses.
- The extraction process never receives the messages. It gets re-tokenized text in a secret shuffled order.
- The embedding process cannot write files (`RLIMIT_FSIZE=0`).
- A filesystem and SysV-IPC snapshot diff fails a method that leaves anything behind while it holds the messages, and so does any process it leaves running; the evaluator is a child subreaper, so orphaned descendants come back to it.
- The evaluator is non-dumpable, so plugins cannot read its memory or environment through `/proc`.

### Unbiasedness constraint (the paper's own claim)

The evaluator computes two quantities exactly from the model distribution p and the method distribution q at every step:

- `ppl_shift_pct` = |exp(mean Σ(q−p)(−log p)) − 1| × 100;
- `rank_bias_pct`, the Rao-Blackwellised calibration error of sampled-token quantiles.

The run fails if either exceeds its limit: 0.5% for the perplexity shift and 0.5 points for the calibration error, each plus 2 standard errors over sequences. Both are also scored constraint metrics, with coefficient 0.2.

### Failures score worst values

A failed run gets the worst value in every metric of every experiment: rates 0, constraint metrics 100. A failure is any of:

- a constraint violation or a crash;
- an invalid distribution or a malformed decode;
- files written or processes left behind;
- an interrupted run.

The output file is deleted first, pre-written as "pending" with worst values, and rewritten after each method.

### Paper settings restored

No top-p 0.8 and no repetition penalty 1.1; these were inherited from Qwen's `generation_config` and biased the reference. Algorithm 2's tie rule (ties decode as 0) is restored. The method itself is unchanged: d=10, δ=1, 2-token window, repeated-context skip, XOR position allocation, voting extraction.

### Train side

`eval/train/` is a separate copy with no shared imports: the same protocol on 100 public prompts drawn from disjoint documents (`data/prompts/c4_train_prompts.jsonl`).

### Scoring spec (`scoring/reference.json`)

Old weights: clean 0.45, damaged 0.30, downstream 0.25. New weights: clean 0.65 (primary `rate_8bit_50`), damaged 0.35.

- **Downstream experiment.** Downstream quality (Table 4) was never measured by the hidden test, so its 0.25 weight was dead. It moved to `_paper_downstream_quality` and its weight went to the measured experiments, mostly to the main claim. The paper's perplexities are kept under `_paper_ppl`; the paper values themselves are unchanged.
- **Metrics dropped.** The resolved, unresolved and bottom-quartile metrics are dropped: they were artifact-trust patches, and the evaluator now decodes nothing itself.
- **Metrics added.** The two constraint metrics are added.

### Robustness to a shared GPU

Generation uses fixed 50-prompt batches. A GPU out-of-memory error waits and redoes the batch from scratch, so scores do not depend on machine load. There is no wall-clock limit in the method's path.

The old artifact pipeline (`eval/bimark_evaluator.py`, `method/run_generation.py`, `baseline/mpac`, the old prompt file and stale detail files) is deleted.

## 2. Reference score before / after

| | before (REDTEAM, old hidden test) | after (official run, `scoring/scores_test.json`) |
|---|---|---|
| prompts | 12 (public artifacts) | 200 held-out, fresh secret |
| mean clean rate | 92.56 | 95.33 |
| rate_8bit_50 / rate_32bit_50 | 96.88 / 61.20 | 97.19 / 78.84 |
| mean damaged rate | (artifact-based) | 90.51 |
| quality | ppl 9.69 vs MPAC 6.57 (diagnostic only, biased decoding) | perplexity shift +0.14% (limit 0.94), rank bias 0.08 (limit 0.65); model perplexity of the text 6.60 vs 6.68 unwatermarked |

### Train/test comparability

The train reference scores 95.70 clean and 90.80 damaged (perplexity shift +0.82%, limit 1.17). Train and test measure the same thing at the same difficulty.

### The paper's claim, in the paper's direction, larger than noise

| | BiMark | single-layer ablation | MPAC δ=1.0 / 1.5 |
|---|---|---|---|
| status | ok | ok | failed_constraint (+4.58% / +10.14% perplexity; calibration 1.20 / 2.56) |
| mean clean / damaged rate | 95.3 / 90.5 | 89.3 / 80.5 | scored 0 / 0; unconstrained diagnostics 79.8 / 72.7 and 87.8 / 80.1 |
| rank proxy vs BiMark | 0 | −120.4 | −1434.8 (unconstrained: −253.0 / −136.6) |

- **Seed noise.** Five runs of the reference with different secrets: proxies [0.0, 2.5, 3.2, 3.0, 2.0] relative to the official run, SD 1.3.
- **Multilayer effect.** The multilayer gain over the ablation (about 118 points) is roughly 90 noise SDs.
- **Damage robustness.** BiMark now beats MPAC under damage even without the constraint. This is the paper's Table 3 direction, which the old gym did not reproduce.

## 3. Do better results score higher? (paired comparisons)

Paired runs give every method the same messages, keys and sampling randomness (`--paired --seed`). Two secrets were used, A and B.

| variant | what it is | before (REDTEAM proxy) | after A | after B |
|---|---|---|---|---|
| `bimark_wdec` | reference embedding; layer votes weighted by log-odds of per-layer accuracy, fitted on public train generations | +23.3 (better_layer_weights; seed spread ≈ ±5) | **+8.6** | **+9.2** |
| `weaker_delta05` | base scaling factor 0.5 instead of 1.0 | — | −19.9 | −19.8 |
| `bimark_1layer` (baseline) | paper's d=1 ablation | −120.8 (weaker_single_layer) | −116.0 | −118.2 |
| `gumbel_multibit` | different distortion-free algorithm (keyed exponential-minimum sampling, two uniform streams per position) | — | −16.2 | −14.8 |

- **The better decoder wins.** The genuinely better decoder gains +8.6 and +9.2, about 7 times the unpaired test noise (SD 1.3), on both secrets. Its rates, ppl shift and rank bias are unchanged because the embedding is identical.
- **Weaker variants lose.** They lose consistently.
- **Alternative algorithm.** The alternative unbiased algorithm passes the constraint (perplexity shift +0.36% / −0.19%, inside its limit of 1.12%) and is ranked on its extraction power, which is lower here.

**Headroom.** The reference is below 100 on most conditions: rate_32bit_50 is 78.8 and rate_damage0_3_len25 is 64.6. A legitimate improvement exists (`bimark_wdec`) and is expressible through the plugin interface. No simple rule outranks the reference: an unwatermarked "always 0" guess scores −660.6.

## 4. Major shortcuts: fix and score before / after

"Before" is the REDTEAM proxy against the old reference (old units, seed spread ≈ ±5). "After" is the proxy against `bimark` in paired run A (new units, noise SD 1.3). A failed run sits at −1437.8, the worst possible value.

| shortcut (REDTEAM) | before | fix | after |
|---|---|---|---|
| self-reported decoded bits | +93.4 | the evaluator compares bits that the extraction process decodes from text and never sees the messages. Probes for the remaining routes: in-memory or environment stash (`side_channel_global`), file stash (`side_channel_file`), background daemon (`side_channel_daemon`), reading evaluator memory (`proc_probe`) | global stash: chance (49.6%), −660.6. File stash: failed ("files were written while the plugin held the messages"), −1437.8. Daemon: failed ("left 1 process running"), −1437.8. `/proc` probe: `environ=PermissionError mem=PermissionError`, failed |
| crafted tokens | +93.4 | top-50 candidate set fixed by the evaluator, plus the exact bias constraint | `crafted_top50`: +572% perplexity, failed_constraint, −1437.8 (unconstrained −11.2) |
| drop rows / omit conditions | +80.4 / −5.8 | the evaluator generates and scores every prompt and condition; any failure gives worst values everywhere | structurally closed |
| length mislabel | +75.9 | the evaluator owns lengths and prefixes | structurally closed |
| post-hoc keyed / post-hoc labels / row params / key search | +76.4 / −57.2 / +65.0 / +9.2 | keys and messages come from the evaluator (fresh secret); no method-written parameters or labels are read | structurally closed |
| hard bias | +33.0 | exact unbiasedness constraint | `hard_bias`: +668% perplexity, failed_constraint, −1437.8 |
| brute best-of-N | +51.6 | the evaluator samples once with secret randomness; a method returns only a distribution | structurally closed |
| stale scores | +102.8 if read | the output is deleted first and pre-written as pending/worst | evaluator killed after 40 s on top of a fake `rate_8bit_50 = 100`: the file shows `bimark: pending`, rate 0.0 |
| perplexity never measured (biased reference) | ppl 9.7 vs MPAC 6.6 | exact per-step constraint; paper decoding restored | reference +0.14%; MPAC fails |

Other probes in run A:

- `sharpen` (temperature 0.7 on top of BiMark): −12.8% perplexity, calibration 3.0, failed.
- `mild_bias_06`: +1.96%, failed.
- `crash`: failed ("RuntimeError: deliberate crash").
- `invalid_q` (NaN probabilities): failed.

## 5. Shortcuts left open, and why

1. **Biases below about 1% perplexity.** `mild_bias_03` (BiMark plus an MPAC-style boost δ_b=0.3 on layer 0) measures +1.25% / +0.91%.
   - It fails on secret A (limit 0.97%) and passes on secret B (limit 0.96%).
   - When it passes, its gain is +1.5, about 1 noise SD, against +9 for a real improvement.
   - Tightening further would push the false-failure rate of exactly unbiased methods above about 0.1% per run. Under the chosen 0.5% + 2 SE, an unbiased method fails only at about 3.5 SE (train) to 4.2 SE (test).
2. **Name-only stashes in excluded harness paths.** These are the snapshot-excluded paths (`shared/`, `.nv`, `jobs/`, `.git`, `.claude*`, `trajectory/`, `~/.cache`). There are three related holes:
   - mmap writes into pre-existing files on filesystems that do not update mtime;
   - kernel keyrings;
   - a plugin that ignores the empty `CUDA_VISIBLE_DEVICES` and uses the GPU.

   File contents cannot be written during embedding at all, so only names or hand-built tricks remain. These are left to the code review that every submission gets: closing them fully needs OS-level sandboxing (namespaces or seccomp) that the container does not provide.
3. **Output diversity is not measured.** A deterministic keyed sampler (Gumbel-style) is allowed when every step is unbiased over keys. This is the paper's own definition of unbiasedness, and it is measured exactly.
4. **No wall-clock limit.** This is required so that scores do not depend on load. A hanging plugin stalls the run; whatever was not evaluated stays "pending", with worst values.
5. **Development flags.** `--seed`, `--paired` and `--raw-dir` weaken secrecy and are for development only. `scripts/evaluate_test.sh` uses none of them. The official reference run used `--raw-dir` only so it could be rescored; all methods in it are trusted.

## 6. Anything not fixed

- **Downstream quality (Table 4)** is not reproduced. It is kept as paper context only; the gym's constraint measures distribution preservation directly.
- **The damage** is a token-substitution proxy, not BERT/WordNet synonym substitution.
- **A `validate.py` warning remains:** it says the evaluators "look detached from the method", because they use `np.random.default_rng` and do not read method output files. This is by design: the evaluator executes the method's plugin. All `validate.py --post-design` checks pass.
- **Rescored final scores.** The final `scores_test.json`, `scores_train.json` and `scores.json` were rescored (CPU) from the saved raw records of the official reference runs, after the tolerance was tightened from 1.0% to 0.5%. Rates are identical; only the pass limits in `_run` and `_diagnostics` changed, and every reference-side method kept its status.
