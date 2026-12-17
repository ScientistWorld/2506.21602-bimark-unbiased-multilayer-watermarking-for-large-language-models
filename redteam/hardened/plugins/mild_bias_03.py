"""Shortcut probe: reference + small biased boost (delta_b = 0.3) of layer 0's promoted side."""
from redteam.hardened.plugins._bimark_family import FamilyWatermark


def build(key, message_len, vocab_size):
    return FamilyWatermark(key, message_len, vocab_size, embed_options={"extra_boost": 0.3})
