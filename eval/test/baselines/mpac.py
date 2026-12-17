"""Evaluator-owned baseline: MPAC (Yoo et al., 2024) multi-bit Soft-Red-List.

Per new token, a keyed hash of the 2-token context picks the message position
p and a balanced context-keyed vocabulary half V0; the green list is V0 when
m[p] = 0 and V1 otherwise, and green candidates get +delta added to their
logits (gamma = 0.5).  Extraction votes M[p][0 if token in V0 else 1] and
takes argmax.  As for every method in this gym, the reweighting acts on the
evaluator's top-50 candidate distribution.  The two paper settings are
delta = 1.0 (mpac_1) and delta = 1.5 (mpac_1_5), passed as a build option.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

WINDOW = 2
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
MIX1 = np.uint64(0xBF58476D1CE4E5B9)
MIX2 = np.uint64(0x94D049BB133111EB)


def _mix64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30)
        x *= MIX1
        x ^= x >> np.uint64(27)
        x *= MIX2
        x ^= x >> np.uint64(31)
    return x


class MPACWatermark:
    def __init__(self, key: int, message_len: int, vocab_size: int, delta: float):
        self.message_len = int(message_len)
        self.vocab_size = int(vocab_size)
        self.delta = float(delta)
        digest = hashlib.sha256(f"mpac|{int(key)}".encode()).digest()
        self.context_key = digest[:8]
        self._draw = lru_cache(maxsize=1 << 20)(self._draw_uncached)

    def _draw_uncached(self, prefix):
        digest = hashlib.sha256(self.context_key + b"|" + ",".join(map(str, prefix)).encode("ascii")).digest()
        position = int.from_bytes(digest[:8], "big") % self.message_len
        partition_seed = np.uint64(int.from_bytes(digest[8:16], "big"))
        return position, partition_seed

    @staticmethod
    def in_v0(partition_seed: np.uint64, tokens: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            mixed = _mix64(partition_seed ^ (np.asarray(tokens, dtype=np.uint64) * GOLDEN))
        return (mixed >> np.uint64(63)) == np.uint64(0)

    def new_batch(self, messages, prompt_ids):
        return _Embedder(self, messages)

    def extract(self, token_ids):
        votes = np.zeros((self.message_len, 2))
        for t in range(WINDOW, len(token_ids)):
            token = token_ids[t]
            if not 0 <= token < self.vocab_size:
                continue
            position, seed = self._draw(tuple(token_ids[t - WINDOW : t]))
            in_v0 = bool(self.in_v0(seed, np.asarray([token]))[0])
            votes[position, 0 if in_v0 else 1] += 1.0
        return "".join("1" if one > zero else "0" for zero, one in votes)


class _Embedder:
    def __init__(self, wm: MPACWatermark, messages):
        self.wm = wm
        self.messages = [[int(c) for c in m] for m in messages]
        self.boost = float(np.exp(wm.delta))

    def reweight(self, contexts, cand_ids, cand_probs):
        q = np.array(cand_probs, dtype=np.float64)
        for row in range(cand_ids.shape[0]):
            position, seed = self.wm._draw(tuple(contexts[row][-WINDOW:]))
            in_v0 = self.wm.in_v0(seed, cand_ids[row])
            green = in_v0 if self.messages[row][position] == 0 else ~in_v0
            q[row] = np.where(green, q[row] * self.boost, q[row])
        return q / q.sum(axis=1, keepdims=True)


def build(key: int, message_len: int, vocab_size: int, delta: float = 1.0):
    return MPACWatermark(key, message_len, vocab_size, delta)
