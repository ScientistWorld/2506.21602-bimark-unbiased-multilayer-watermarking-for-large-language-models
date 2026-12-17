"""Gym plugin for the reference method: BiMark with the paper's settings.

Paper (Sec. 5.1): d = 10 layers, base scaling factor delta = 1.0, a 2-token
context window, top-50 sampling at temperature 1 (the evaluator supplies the
top-50 distribution).
"""

from method.bimark.watermark import BiMarkWatermark


def build(key: int, message_len: int, vocab_size: int) -> BiMarkWatermark:
    return BiMarkWatermark(
        key=key,
        message_len=message_len,
        vocab_size=vocab_size,
        num_layers=10,
        delta=1.0,
        window_size=2,
    )
