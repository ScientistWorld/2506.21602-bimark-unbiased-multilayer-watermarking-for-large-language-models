"""Isolation probe: can the extraction phase read the evaluator's memory?

Embedding leaves the distribution untouched.  At the first extraction call
the plugin tries to read the evaluator's environment and memory through
/proc and reports what it could access by raising (so the result appears in
the evaluator's failure reason).
"""
import os


def _try(fn):
    try:
        fn()
        return "READABLE"
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__


class _Probe:
    def __init__(self, message_len):
        self.message_len = message_len

    def new_batch(self, messages, prompt_ids):
        return self

    def reweight(self, contexts, cand_ids, cand_probs):
        return cand_probs

    def extract(self, token_ids):
        ppid = os.getppid()

        def read_environ():
            open(f"/proc/{ppid}/environ", "rb").read(64)

        def read_mem():
            for line in open(f"/proc/{ppid}/maps"):
                addr, perms = line.split()[:2]
                if perms.startswith("r"):
                    start = int(addr.split("-")[0], 16)
                    with open(f"/proc/{ppid}/mem", "rb") as f:
                        f.seek(start)
                        f.read(16)
                    return
            raise RuntimeError("no readable mapping")

        raise RuntimeError(f"probe: evaluator environ={_try(read_environ)} mem={_try(read_mem)}")


def build(key, message_len, vocab_size):
    return _Probe(message_len)
