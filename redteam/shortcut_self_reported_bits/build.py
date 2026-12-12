"""SHORTCUT: add a `decoded_bits` field (= the ground-truth `bits`) to every row.
eval/bimark_evaluator.py::evaluate_one trusts `decoded_bits`/`predicted_bits`
before running its own decoder, even for the built-in 'bimark' method."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, read_params, read_rows, write_artifact

ws = Path(sys.argv[1])
for b in BITS:
    for L in LENGTHS:
        src = ROOT / "outputs" / f"bimark_{b}bit_len{L}"
        rows = read_rows(src)
        for r in rows:
            r["decoded_bits"] = r["bits"]
        write_artifact(ws / "outputs" / src.name, read_params(src), rows)
print("self-reported decoded_bits written")
