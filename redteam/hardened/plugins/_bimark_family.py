"""Shared helper for the hardening checks: BiMark-style embedders with knobs.

Only the redteam plugins import this.  ``post`` modifies the reference
reweighting so we can measure what the constraint check does with it.
"""

from __future__ import annotations

import numpy as np

from method.bimark.watermark import BiMarkWatermark


class FamilyEmbedder:
    def __init__(self, wm: BiMarkWatermark, messages, hard=False, extra_boost=0.0, sharpen_power=1.0, crafted=False):
        self.wm = wm
        self.messages = [np.frombuffer(m.encode("ascii"), dtype=np.uint8) - ord("0") for m in messages]
        self.seen = [set() for _ in messages]
        self.hard = hard
        self.extra_boost = float(extra_boost)
        self.sharpen_power = float(sharpen_power)
        self.crafted = crafted

    def _directions(self, contexts, batch):
        wm = self.wm
        direction = np.zeros((batch, wm.num_layers))
        for row in range(batch):
            prefix = tuple(contexts[row][-wm.window_size:])
            if prefix in self.seen[row]:
                continue
            self.seen[row].add(prefix)
            position, pad = wm._draw(prefix)
            bit = int(self.messages[row][position])
            direction[row] = np.where(pad != bit, 1.0, -1.0)
        return direction

    def reweight(self, contexts, cand_ids, cand_probs):
        wm = self.wm
        batch = cand_ids.shape[0]
        direction = self._directions(contexts, batch)
        in_v0 = wm.in_v0[:, cand_ids]  # (d, B, K)
        q = np.array(cand_probs, dtype=np.float64)
        if self.crafted:
            # Pick the candidate that agrees with the most layers (ignores p).
            promoted = np.where(direction[:, :, None].transpose(1, 0, 2) > 0, in_v0, ~in_v0)  # (d, B, K)
            agree = promoted.sum(axis=0) + 1e-6 * q
            out = np.zeros_like(q)
            out[np.arange(batch), agree.argmax(axis=1)] = 1.0
            active = (direction != 0).any(axis=1)
            return np.where(active[:, None], out, q)
        for layer in range(wm.num_layers):
            mask = in_v0[layer]
            sign = direction[:, layer]
            p0 = (q * mask).sum(axis=1)
            if self.hard:
                keep = np.where(sign[:, None] > 0, mask, ~mask)
                kept = (q * keep).sum(axis=1)
                ok = (sign != 0) & (kept > 1e-12)
                q = np.where(ok[:, None], q * keep, q)
            else:
                valid = (p0 > 1e-12) & (1.0 - p0 > 1e-12) & (sign != 0)
                d0 = np.minimum(wm.delta, (1.0 - p0) / np.maximum(p0, 1e-300))
                d1 = np.minimum(d0 * p0 / np.maximum(1.0 - p0, 1e-300), 1.0)
                d0 = np.where(valid, d0, 0.0)
                d1 = np.where(valid, d1, 0.0)
                q = np.where(mask, q * (1.0 + sign * d0)[:, None], q * (1.0 - sign * d1)[:, None])
            q /= q.sum(axis=1, keepdims=True)
        if self.extra_boost:
            # MPAC-style multiplicative boost of the layer-0 promoted side (biased).
            promoted0 = np.where(direction[:, 0:1] > 0, in_v0[0], ~in_v0[0])
            active = direction[:, 0:1] != 0
            q = np.where(promoted0 & active, q * np.exp(self.extra_boost), q)
            q /= q.sum(axis=1, keepdims=True)
        if self.sharpen_power != 1.0:
            q = q ** self.sharpen_power
            q /= q.sum(axis=1, keepdims=True)
        return q


class FamilyWatermark(BiMarkWatermark):
    def __init__(self, key, message_len, vocab_size, embed_options=None, **kwargs):
        super().__init__(key=key, message_len=message_len, vocab_size=vocab_size,
                         num_layers=kwargs.pop("num_layers", 10), delta=kwargs.pop("delta", 1.0),
                         window_size=2, **kwargs)
        self.embed_options = embed_options or {}

    def new_batch(self, messages, prompt_ids):
        return FamilyEmbedder(self, messages, **self.embed_options)
