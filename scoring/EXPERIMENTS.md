# Experiment Overview

## clean_message_extraction

Establishes the central claim: a generated passage can carry a multi-bit message that is recovered accurately for several message sizes and output lengths, *without* biasing the language model's next-token distributions. Each method embeds secret random messages (fresh at every evaluation run) into 300-token continuations of held-out news prompts; the evaluator recovers nothing itself but compares the method's decoded bits from the text with the truth on 50/100/200/300-token prefixes, for 8-, 16- and 32-bit messages.

The two constraint metrics (`ppl_shift_pct`, `rank_bias_pct`) measure, exactly from the per-step distributions, whether the watermark changes what the model would generate. A method beyond the tolerance is scored as failed in every metric of every experiment, so higher extraction bought with a biased distribution cannot rank. Scale-down: Qwen2.5-1.5B-Instruct instead of Llama3-8B and 200 hidden prompts instead of 1000 per setting.

## damaged_8bit_extraction

Establishes robustness: whether an 8-bit message is still recovered after 10%, 20% or 30% of the tokens of a 25-300 token prefix are substituted. The damage is applied by the evaluator; the paper's BERT/WordNet synonym substitution is replaced by a token-substitution proxy so the benchmark stays offline and deterministic given the run's secret.
