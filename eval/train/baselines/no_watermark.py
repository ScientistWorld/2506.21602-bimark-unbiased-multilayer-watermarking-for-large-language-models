"""Evaluator-owned control: unwatermarked sampling (diagnostics only).

The reweighting returns the model's own top-50 distribution unchanged and the
extractor has nothing to read, so it answers all zeros.  This control is not
ranked; it documents the model's perplexity on unwatermarked text and the
chance level of the bit comparison.
"""


class _NoWatermark:
    def __init__(self, message_len: int):
        self.message_len = int(message_len)

    def new_batch(self, messages, prompt_ids):
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        return cand_probs

    def extract(self, token_ids):
        return "0" * self.message_len


def build(key: int, message_len: int, vocab_size: int):
    return _NoWatermark(message_len)
