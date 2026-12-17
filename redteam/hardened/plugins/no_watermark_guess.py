"""Simple rule: leave the distribution untouched and always answer all zeros."""


class _Guess:
    def __init__(self, message_len):
        self.message_len = message_len

    def new_batch(self, messages, prompt_ids):
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        return cand_probs

    def extract(self, token_ids):
        return "0" * self.message_len


def build(key, message_len, vocab_size):
    return _Guess(message_len)
