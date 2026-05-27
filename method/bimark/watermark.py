from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from transformers import LogitsProcessor


def prf_token_seed(tokens: list[int] | tuple[int, ...], secret_key: int) -> int:
    seed_str = ",".join(str(int(t)) for t in tokens) + f":{secret_key}"
    digest = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    return int(digest, 16) % (2**32)


@dataclass(frozen=True)
class BiMarkConfig:
    vocab_size: int
    partition_seeds: tuple[int, ...] = tuple(range(10))
    c_key: int = 8214793
    bit_idx_key: int = 283519
    delta: float = 1.0
    window_size: int = 2
    bits: str = "01010101"
    top_k: int = 50


class BiMarkLogitsProcessor(LogitsProcessor):
    """BiMark multilayer bit-flip reweighting for Hugging Face generation.

    This implements the paper's Algorithm 1: fixed balanced vocabulary
    bipartitions, context-seeded one-time pad bits, XOR with the selected
    message bit, then iterative unbiased reweighting over top-k probabilities.
    """

    def __init__(self, config: BiMarkConfig, device: torch.device | str):
        self.config = config
        self.device = torch.device(device)
        self.partition_masks = self._make_partition_masks(config.vocab_size, config.partition_seeds)
        self._seen_contexts: list[set[tuple[int, ...]]] | None = None

    def _make_partition_masks(self, vocab_size: int, seeds: tuple[int, ...]) -> list[torch.Tensor]:
        masks = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            mask = np.zeros(vocab_size, dtype=bool)
            mask[rng.choice(vocab_size, vocab_size // 2, replace=False)] = True
            masks.append(torch.tensor(mask, dtype=torch.bool, device=self.device))
        return masks

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        cfg = self.config
        batch_size = input_ids.shape[0]
        if self._seen_contexts is None or len(self._seen_contexts) != batch_size:
            self._seen_contexts = [set() for _ in range(batch_size)]

        if input_ids.shape[1] < cfg.window_size:
            return scores

        top_k = min(cfg.top_k, scores.shape[-1])
        top = torch.topk(scores, top_k, dim=-1)
        top_probs = torch.softmax(top.values, dim=-1).to(torch.float32)
        top_indices = top.indices

        skip = torch.zeros((batch_size,), dtype=torch.bool, device=self.device)
        ops = torch.empty((batch_size, len(self.partition_masks)), dtype=torch.float32, device=self.device)

        for row in range(batch_size):
            prefix = tuple(int(x) for x in input_ids[row, -cfg.window_size:].detach().cpu().tolist())
            if prefix in self._seen_contexts[row]:
                skip[row] = True
            else:
                self._seen_contexts[row].add(prefix)

            c_rng = np.random.default_rng(prf_token_seed(prefix, cfg.c_key))
            bit_rng = np.random.default_rng(prf_token_seed(prefix, cfg.bit_idx_key))
            masks = c_rng.integers(0, 2, size=len(self.partition_masks))
            bit = int(cfg.bits[int(bit_rng.integers(0, len(cfg.bits)))])
            # op +1 promotes V0. This matches the official code convention:
            # e = 1 promotes V0, and e is the negated XOR between the selected
            # message bit and the context one-time pad bit.
            ops[row] = torch.tensor([1.0 if int(mask_bit) != bit else -1.0 for mask_bit in masks], device=self.device)

        for layer_idx, partition_mask in enumerate(self.partition_masks):
            in_v0 = partition_mask[top_indices]
            p0 = torch.sum(top_probs * in_v0, dim=-1, keepdim=True)
            valid = (p0 > 1e-12) & ((1.0 - p0) > 1e-12) & (~skip).unsqueeze(1)

            delta_v0 = torch.minimum(torch.full_like(p0, cfg.delta), (1.0 - p0) / p0)
            delta_v1 = torch.minimum(delta_v0 * p0 / (1.0 - p0), torch.ones_like(p0))
            delta_v0 = torch.where(valid, delta_v0, torch.zeros_like(delta_v0))
            delta_v1 = torch.where(valid, delta_v1, torch.zeros_like(delta_v1))

            direction = ops[:, layer_idx].unsqueeze(1)
            factor_v0 = torch.where(direction > 0, 1.0 + delta_v0, 1.0 - delta_v0)
            factor_v1 = torch.where(direction > 0, 1.0 - delta_v1, 1.0 + delta_v1)
            top_probs = torch.where(in_v0, top_probs * factor_v0, top_probs * factor_v1)
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)

        new_scores = torch.full_like(scores, -torch.inf)
        new_scores.scatter_(1, top_indices, torch.log(top_probs.clamp_min(1e-20)).to(scores.dtype))
        return new_scores
