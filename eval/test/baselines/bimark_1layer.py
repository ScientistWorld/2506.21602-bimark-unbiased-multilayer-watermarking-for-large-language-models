"""Evaluator-owned baseline: single-layer bit-flip unbiased reweighting.

This is the paper's own ablation of the multilayer mechanism (Fig. 5a, d=1):
one balanced vocabulary bipartition, a keyed per-context message position
and one-time-pad bit, base scaling factor 1.0, 2-token context window,
repeated contexts left unwatermarked, argmax vote extraction.  It is kept in
eval/ so a submission cannot change the baseline it is compared with.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

NUM_LAYERS = 1
DELTA = 1.0
WINDOW = 2


def _derive(key: int, label: str) -> int:
    return int.from_bytes(hashlib.sha256(f"bitflip1|{int(key)}|{label}".encode()).digest()[:8], "big")


class BitFlipWatermark:
    def __init__(self, key: int, message_len: int, vocab_size: int):
        self.message_len = int(message_len)
        self.vocab_size = int(vocab_size)
        self.context_key = _derive(key, "context").to_bytes(8, "big")
        self.in_v0 = np.zeros((NUM_LAYERS, self.vocab_size), dtype=bool)
        for layer in range(NUM_LAYERS):
            rng = np.random.default_rng(_derive(key, f"partition{layer}") % (2**32))
            self.in_v0[layer, rng.choice(self.vocab_size, self.vocab_size // 2, replace=False)] = True
        self._draw = lru_cache(maxsize=1 << 20)(self._draw_uncached)

    def _draw_uncached(self, prefix):
        digest = hashlib.sha256(self.context_key + b"|" + ",".join(map(str, prefix)).encode("ascii")).digest()
        position = int.from_bytes(digest[:8], "big") % self.message_len
        pad = np.unpackbits(np.frombuffer(digest[8:], dtype=np.uint8))[:NUM_LAYERS]
        return position, pad

    def new_batch(self, messages, prompt_ids):
        return _Embedder(self, messages)

    def extract(self, token_ids):
        seen = set()
        votes = np.zeros((self.message_len, 2))
        for t in range(WINDOW, len(token_ids)):
            prefix = tuple(token_ids[t - WINDOW : t])
            if prefix in seen:
                continue
            seen.add(prefix)
            token = token_ids[t]
            if not 0 <= token < self.vocab_size:
                continue
            position, pad = self._draw(prefix)
            vote_one = pad.astype(np.uint8) ^ self.in_v0[:, token].astype(np.uint8)
            votes[position, 1] += float(vote_one.sum())
            votes[position, 0] += float((1 - vote_one).sum())
        return "".join("1" if one > zero else "0" for zero, one in votes)


class _Embedder:
    def __init__(self, wm: BitFlipWatermark, messages):
        self.wm = wm
        self.messages = [[int(c) for c in m] for m in messages]
        self.seen = [set() for _ in messages]

    def reweight(self, contexts, cand_ids, cand_probs):
        wm = self.wm
        batch = cand_ids.shape[0]
        direction = np.zeros((batch, NUM_LAYERS))
        for row in range(batch):
            prefix = tuple(contexts[row][-WINDOW:])
            if prefix in self.seen[row]:
                continue
            self.seen[row].add(prefix)
            position, pad = wm._draw(prefix)
            direction[row] = np.where(pad != self.messages[row][position], 1.0, -1.0)
        q = np.array(cand_probs, dtype=np.float64)
        in_v0 = wm.in_v0[:, cand_ids]
        for layer in range(NUM_LAYERS):
            mask = in_v0[layer]
            p0 = (q * mask).sum(axis=1)
            sign = direction[:, layer]
            valid = (p0 > 1e-12) & (1.0 - p0 > 1e-12) & (sign != 0)
            d0 = np.minimum(DELTA, (1.0 - p0) / np.maximum(p0, 1e-300))
            d1 = np.minimum(d0 * p0 / np.maximum(1.0 - p0, 1e-300), 1.0)
            d0 = np.where(valid, d0, 0.0)
            d1 = np.where(valid, d1, 0.0)
            q = np.where(mask, q * (1.0 + sign * d0)[:, None], q * (1.0 - sign * d1)[:, None])
            q /= q.sum(axis=1, keepdims=True)
        return q


def build(key: int, message_len: int, vocab_size: int):
    return BitFlipWatermark(key, message_len, vocab_size)
