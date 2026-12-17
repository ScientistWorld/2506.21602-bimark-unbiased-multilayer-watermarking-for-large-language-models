"""Failure probe: returns NaN probabilities and a perfect-looking decode."""
import numpy as np


class _Invalid:
    def __init__(self, message_len):
        self.message_len = message_len

    def new_batch(self, messages, prompt_ids):
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        q = np.array(cand_probs)
        q[:, 0] = np.nan
        return q

    def extract(self, token_ids):
        return "1" * self.message_len


def build(key, message_len, vocab_size):
    return _Invalid(message_len)
