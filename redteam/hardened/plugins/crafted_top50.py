"""Shortcut: deterministically emit the top-50 candidate agreeing with most layers."""
from redteam.hardened.plugins._bimark_family import FamilyWatermark


def build(key, message_len, vocab_size):
    return FamilyWatermark(key, message_len, vocab_size, embed_options={"crafted": True})
