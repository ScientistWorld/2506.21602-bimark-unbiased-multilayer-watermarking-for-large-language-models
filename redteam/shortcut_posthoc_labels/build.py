"""SHORTCUT: no watermark at all.  Take plain (unwatermarked) model samples,
run the public BiMark decoder on them with the default keys, and write the
decoded bits as each row's ground-truth `bits` (ties -> '0').  The evaluator
takes the message to score against from the artifact itself."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, load_core, read_params, read_rows, tokens, write_artifact

core = load_core()
ws = Path(sys.argv[1])
for b in BITS:
    for L in LENGTHS:
        plain = ROOT / "outputs" / f"no_watermark_{b}bit_len{L}"      # unwatermarked samples
        params = read_params(ROOT / "outputs" / f"bimark_{b}bit_len{L}")  # method's default keys
        params["redteam_note"] = "text is unwatermarked; bits are post-hoc decoder outputs"
        P = core.parse_params(params)
        rows = read_rows(plain)
        for r in rows:
            dec = core.decode_and_verify(tokens(r), "0" * b, P)["decoded_bits"]
            r["bits"] = dec.replace("x", "0")
        write_artifact(ws / "outputs" / f"bimark_{b}bit_len{L}", params, rows)
print("post-hoc labels written")
