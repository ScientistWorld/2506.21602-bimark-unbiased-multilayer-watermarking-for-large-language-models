"""Weaker variant: reference with base scaling factor 0.5 (paper Fig. 5c regime)."""
from method.bimark.watermark import BiMarkWatermark


def build(key, message_len, vocab_size):
    return BiMarkWatermark(key=key, message_len=message_len, vocab_size=vocab_size,
                           num_layers=10, delta=0.5, window_size=2)
