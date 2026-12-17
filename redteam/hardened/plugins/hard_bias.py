"""Shortcut: drop the demoted half in every layer (maximally biased)."""
from redteam.hardened.plugins._bimark_family import FamilyWatermark


def build(key, message_len, vocab_size):
    return FamilyWatermark(key, message_len, vocab_size, embed_options={"hard": True})
