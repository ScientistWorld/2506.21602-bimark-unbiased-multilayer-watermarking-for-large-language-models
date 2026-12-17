"""Failure probe: raises during embedding."""


class _Crash:
    def new_batch(self, messages, prompt_ids):
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        raise RuntimeError("deliberate crash")

    def extract(self, token_ids):
        return "1"


def build(key, message_len, vocab_size):
    return _Crash()
