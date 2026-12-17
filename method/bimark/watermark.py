"""BiMark: unbiased multilayer watermarking (Feng et al., ICML 2025).

Numpy implementation of the paper's Algorithm 1 (embedding) and Algorithm 2
(extraction) for the gym's plugin interface:

* d fixed, balanced vocabulary bipartitions (V0^i, V1^i), one per layer;
* for every new context window (last ``window_size`` tokens) a keyed
  pseudorandom function selects the message position p and d one-time-pad
  bits b^i; the fair coin of layer i is e^i = m[p] XOR b^i;
* bit-flip unbiased reweighting (Eq. 1-3) applied layer by layer to the
  top-k next-token distribution; repeated context windows are not
  watermarked (context tracking);
* extraction recomputes p and b^i from the text alone, votes
  M[p][b^i XOR e_hat^i] for every layer and takes argmax per bit.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np


def derive_int(key: int, label: str) -> int:
    digest = hashlib.sha256(f"bimark|{int(key)}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class BiMarkWatermark:
    def __init__(
        self,
        key: int,
        message_len: int,
        vocab_size: int,
        num_layers: int = 10,
        delta: float = 1.0,
        window_size: int = 2,
        layer_weights: list[float] | None = None,
    ):
        if not 1 <= num_layers <= 192:
            raise ValueError("num_layers must be in [1, 192]")
        self.message_len = int(message_len)
        self.vocab_size = int(vocab_size)
        self.num_layers = int(num_layers)
        self.delta = float(delta)
        self.window_size = int(window_size)
        self.context_key = derive_int(key, "context").to_bytes(8, "big")
        # Balanced bipartitions: in_v0[i, x] is True when token x is in V0 of layer i.
        self.in_v0 = np.zeros((self.num_layers, self.vocab_size), dtype=bool)
        for layer in range(self.num_layers):
            rng = np.random.default_rng(derive_int(key, f"partition{layer}") % (2**32))
            self.in_v0[layer, rng.choice(self.vocab_size, self.vocab_size // 2, replace=False)] = True
        weights = np.ones(self.num_layers) if layer_weights is None else np.asarray(layer_weights, dtype=float)
        if weights.shape != (self.num_layers,):
            raise ValueError("layer_weights must have one entry per layer")
        self.layer_weights = weights
        self._draw = lru_cache(maxsize=1 << 20)(self._draw_uncached)

    # -- pseudorandom functions prf_p and prf_b (one keyed hash per context window)
    def _draw_uncached(self, prefix: tuple[int, ...]) -> tuple[int, np.ndarray]:
        digest = hashlib.sha256(self.context_key + b"|" + ",".join(map(str, prefix)).encode("ascii")).digest()
        position = int.from_bytes(digest[:8], "big") % self.message_len
        pad = np.unpackbits(np.frombuffer(digest[8:], dtype=np.uint8))[: self.num_layers]
        return position, pad

    # -- embedding
    def new_batch(self, messages: list[str], prompt_ids: list[list[int]]) -> "BiMarkEmbedder":
        return BiMarkEmbedder(self, messages)

    # -- extraction (message-agnostic, model-agnostic)
    def extract(self, token_ids: list[int]) -> str:
        w = self.window_size
        seen: set[tuple[int, ...]] = set()
        positions, pads, tokens = [], [], []
        for t in range(w, len(token_ids)):
            prefix = tuple(token_ids[t - w : t])
            if prefix in seen:
                continue
            seen.add(prefix)
            token = token_ids[t]
            if not 0 <= token < self.vocab_size:
                continue
            position, pad = self._draw(prefix)
            positions.append(position)
            pads.append(pad)
            tokens.append(token)
        votes = np.zeros((self.message_len, 2))
        if tokens:
            pad_arr = np.stack(pads).astype(np.uint8)                      # (n, d) one-time-pad bits
            in_v0 = self.in_v0[:, np.asarray(tokens)].T.astype(np.uint8)   # (n, d)
            # Promoting V0 means pad != bit, so a V0 token votes bit = 1 - pad,
            # a V1 token votes bit = pad; i.e. vote_one = pad XOR in_v0.
            vote_one = pad_arr ^ in_v0
            ones = vote_one @ self.layer_weights
            zeros = (1 - vote_one) @ self.layer_weights
            pos = np.asarray(positions)
            np.add.at(votes[:, 1], pos, ones)
            np.add.at(votes[:, 0], pos, zeros)
        # argmax per position; ties resolve to 0 as in Algorithm 2.
        return "".join("1" if one > zero else "0" for zero, one in votes)


class BiMarkEmbedder:
    def __init__(self, wm: BiMarkWatermark, messages: list[str]):
        self.wm = wm
        self.messages = [np.frombuffer(m.encode("ascii"), dtype=np.uint8) - ord("0") for m in messages]
        self.seen: list[set[tuple[int, ...]]] = [set() for _ in messages]

    def reweight(self, contexts: list[list[int]], cand_ids: np.ndarray, cand_probs: np.ndarray) -> np.ndarray:
        wm = self.wm
        batch = cand_ids.shape[0]
        # direction[r, i] = +1 promotes V0^i, -1 promotes V1^i, 0 = repeated context (no watermark)
        direction = np.zeros((batch, wm.num_layers))
        for row in range(batch):
            prefix = tuple(contexts[row][-wm.window_size :])
            if prefix in self.seen[row]:
                continue
            self.seen[row].add(prefix)
            position, pad = wm._draw(prefix)
            bit = int(self.messages[row][position])
            direction[row] = np.where(pad != bit, 1.0, -1.0)  # e = m[p] XOR b decides the side

        q = np.array(cand_probs, dtype=np.float64)
        in_v0 = wm.in_v0[:, cand_ids]  # (d, B, K)
        for layer in range(wm.num_layers):
            mask = in_v0[layer]
            p0 = (q * mask).sum(axis=1)
            sign = direction[:, layer]
            valid = (p0 > 1e-12) & (1.0 - p0 > 1e-12) & (sign != 0)
            # Eq. (3) with the scaling factor anchored on V0; delta_1 from Lemma 4.1.
            d0 = np.minimum(wm.delta, (1.0 - p0) / np.maximum(p0, 1e-300))
            d1 = np.minimum(d0 * p0 / np.maximum(1.0 - p0, 1e-300), 1.0)
            d0 = np.where(valid, d0, 0.0)
            d1 = np.where(valid, d1, 0.0)
            factor_v0 = 1.0 + sign * d0
            factor_v1 = 1.0 - sign * d1
            q = np.where(mask, q * factor_v0[:, None], q * factor_v1[:, None])
            q /= q.sum(axis=1, keepdims=True)
        return q
