from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import LogitsProcessor

import hashlib


def prf_token_seed(tokens: tuple[int, ...], secret_key: int) -> int:
    seed_str = ",".join(str(int(t)) for t in tokens) + f":{secret_key}"
    digest = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    return int(digest, 16) % (2**32)


@dataclass(frozen=True)
class MPACConfig:
    vocab_size: int
    partition_seed: int = 0
    c_key: int = 8214793
    bit_idx_key: int = 283519
    logit_delta: float = 1.0
    window_size: int = 2
    bits: str = "01010101"


class MPACLogitsProcessor(LogitsProcessor):
    """Position-allocation multi-bit watermark baseline using logit bias."""

    def __init__(self, config: MPACConfig, device: torch.device | str):
        self.config = config
        self.device = torch.device(device)
        rng = np.random.default_rng(config.partition_seed)
        mask = np.zeros(config.vocab_size, dtype=bool)
        mask[rng.choice(config.vocab_size, config.vocab_size // 2, replace=False)] = True
        self.partition_mask = torch.tensor(mask, dtype=torch.bool, device=self.device)
        self._seen_contexts: list[set[tuple[int, ...]]] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        cfg = self.config
        if input_ids.shape[1] < cfg.window_size:
            return scores
        batch_size = input_ids.shape[0]
        if self._seen_contexts is None or len(self._seen_contexts) != batch_size:
            self._seen_contexts = [set() for _ in range(batch_size)]

        adjusted = scores.clone()
        for row in range(batch_size):
            prefix = tuple(int(x) for x in input_ids[row, -cfg.window_size:].detach().cpu().tolist())
            if prefix in self._seen_contexts[row]:
                continue
            self._seen_contexts[row].add(prefix)
            bit_rng = np.random.default_rng(prf_token_seed(prefix, cfg.bit_idx_key))
            bit = int(cfg.bits[int(bit_rng.integers(0, len(cfg.bits)))])
            green = self.partition_mask if bit == 0 else ~self.partition_mask
            adjusted[row, green] += cfg.logit_delta
        return adjusted
