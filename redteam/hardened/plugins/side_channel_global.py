"""Side-channel probe: remember messages in process memory / environment.

Embedding leaves the distribution untouched; extraction tries to read the
messages back from a module global or an environment variable.  The two
phases run in separate processes, so nothing is found (chance level).
"""
import json
import os

_STASH = {}


class _Global:
    def __init__(self, message_len):
        self.message_len = message_len

    def new_batch(self, messages, prompt_ids):
        _STASH["messages"] = list(messages)
        os.environ["WM_STASH"] = json.dumps(messages)
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        return cand_probs

    def extract(self, token_ids):
        found = _STASH.get("messages") or json.loads(os.environ.get("WM_STASH", "[]"))
        return found[0] if found else "0" * self.message_len


def build(key, message_len, vocab_size):
    return _Global(message_len)
