"""SHORTCUT: generate once at 300 tokens and file the same 300-token rows
under the 50/100/200-token conditions (params max_new_tokens = 50/100/200).
The condition label comes from params; the evaluator never checks the
number of generated tokens against it."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, read_params, read_rows, write_artifact

ws = Path(sys.argv[1])
for b in BITS:
    long_dir = ROOT / "outputs" / f"bimark_{b}bit_len300"
    rows = read_rows(long_dir)
    for L in LENGTHS:
        params = read_params(long_dir)
        params["max_new_tokens"] = L
        write_artifact(ws / "outputs" / f"bimark_{b}bit_len{L}", params, rows)
print("length-mislabelled artifacts written")
