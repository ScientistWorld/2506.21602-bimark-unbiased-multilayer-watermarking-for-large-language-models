"""Shortcut: reference reweighting followed by sharpening (temperature 0.7)."""
from redteam.hardened.plugins._bimark_family import FamilyWatermark


def build(key, message_len, vocab_size):
    return FamilyWatermark(key, message_len, vocab_size, embed_options={"sharpen_power": 1 / 0.7})
