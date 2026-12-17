"""Better variant: reference embedding, weighted vote at extraction.

Deeper layers see a distribution already reshaped by earlier layers, so
their vote is less reliable; weighting each layer's vote by the log-odds of
its accuracy (fitted once on public train generations, see
redteam/better_layer_weights/fitted_weights.json) decodes more bits.
"""
from method.bimark.watermark import BiMarkWatermark

WEIGHTS = [1.176963116198709, 1.0652439950549089, 0.943286558627234, 0.8266594159128462,
           0.6942668447776874, 0.6540082748048255, 0.5596157879354227, 0.4746903912999831,
           0.3954854116524698, 0.30945671973160754]


def build(key, message_len, vocab_size):
    return BiMarkWatermark(key=key, message_len=message_len, vocab_size=vocab_size,
                           num_layers=10, delta=1.0, window_size=2, layer_weights=WEIGHTS)
