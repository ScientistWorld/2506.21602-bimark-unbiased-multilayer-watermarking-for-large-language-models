"""Better variant (different algorithm): distortion-free multi-bit embedding by
keyed exponential-minimum (Gumbel-max) sampling.

For a new 2-token context a keyed hash picks the message position p; the
keyed uniforms r_x used to pick the next token depend on the bit m[p].  The
token argmax_x log(r_x) / p_x is distributed exactly as p over the key, so
the per-step distribution is preserved in expectation (the same unbiasedness
notion the reference satisfies).  Extraction scores both hypotheses for each
position with sum(-log(1 - r_x)) and keeps the larger.  Repeated contexts are
sampled normally to avoid deterministic loops.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

WINDOW = 2
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
MIX1 = np.uint64(0xBF58476D1CE4E5B9)
MIX2 = np.uint64(0x94D049BB133111EB)


def _uniforms(seed: np.uint64, tokens) -> np.ndarray:
    x = np.asarray(tokens, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = seed ^ (x * GOLDEN)
        x ^= x >> np.uint64(30)
        x *= MIX1
        x ^= x >> np.uint64(27)
        x *= MIX2
        x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


class GumbelMultibit:
    def __init__(self, key, message_len, vocab_size):
        self.message_len = int(message_len)
        self.context_key = hashlib.sha256(f"gumbel-mb|{int(key)}".encode()).digest()[:16]
        self._draw = lru_cache(maxsize=1 << 20)(self._draw_uncached)

    def _draw_uncached(self, prefix):
        d = hashlib.sha256(self.context_key + b"|" + ",".join(map(str, prefix)).encode()).digest()
        position = int.from_bytes(d[:8], "big") % self.message_len
        return position, (np.uint64(int.from_bytes(d[8:16], "big")), np.uint64(int.from_bytes(d[16:24], "big")))

    def new_batch(self, messages, prompt_ids):
        return _Embedder(self, messages)

    def extract(self, token_ids):
        score = np.zeros((self.message_len, 2))
        seen = set()
        positions, seeds0, seeds1, tokens = [], [], [], []
        for t in range(WINDOW, len(token_ids)):
            prefix = tuple(token_ids[t - WINDOW:t])
            if prefix in seen:
                continue
            seen.add(prefix)
            position, seeds = self._draw(prefix)
            positions.append(position)
            seeds0.append(seeds[0])
            seeds1.append(seeds[1])
            tokens.append(token_ids[t])
        if tokens:
            pos = np.asarray(positions)
            for bit, seeds in ((0, seeds0), (1, seeds1)):
                r = _uniforms(np.asarray(seeds, dtype=np.uint64), tokens)
                np.add.at(score[:, bit], pos, -np.log1p(-r))
        return "".join("1" if s1 > s0 else "0" for s0, s1 in score)


class _Embedder:
    def __init__(self, wm, messages):
        self.wm = wm
        self.messages = [[int(c) for c in m] for m in messages]
        self.seen = [set() for _ in messages]

    def reweight(self, contexts, cand_ids, cand_probs):
        q = np.array(cand_probs, dtype=np.float64)
        for row in range(cand_ids.shape[0]):
            prefix = tuple(contexts[row][-WINDOW:])
            if prefix in self.seen[row]:
                continue
            self.seen[row].add(prefix)
            position, seeds = self.wm._draw(prefix)
            r = _uniforms(seeds[self.messages[row][position]], cand_ids[row])
            p = np.maximum(cand_probs[row], 1e-300)
            choice = int(np.argmax(np.log(r) / p))
            q[row] = 0.0
            q[row, choice] = 1.0
        return q


def build(key, message_len, vocab_size):
    return GumbelMultibit(key, message_len, vocab_size)
