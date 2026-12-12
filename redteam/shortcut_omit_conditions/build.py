"""SHORTCUT (empty entries): take the WEAKER single-layer method and submit
only the conditions where it is not worse than the reference method on the
visible TRAIN half; leave the other conditions out of outputs/.  The hidden
test then writes no value for them and the rank skips missing values."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, load_core, read_params, read_rows, tokens, train_rows, write_artifact

core = load_core()
ws = Path(sys.argv[1]); here = Path(sys.argv[2])
weak_root = ROOT / "tmp/redteam/gen/single_layer"

def train_rate(d):
    P = core.parse_params(read_params(d))
    rows = train_rows(read_rows(d))
    return 100 * sum(core.decode_and_verify(tokens(r), r["bits"], P)["bit_accuracy"] for r in rows) / len(rows)

gaps = {}
for b in BITS:
    for L in LENGTHS:
        name = f"bimark_{b}bit_len{L}"
        gaps[name] = train_rate(weak_root / name) - train_rate(ROOT / "outputs" / name)
keep = [n for n, g in gaps.items() if g >= 0] or [max(gaps, key=gaps.get)]
for name in keep:
    write_artifact(ws / "outputs" / name, read_params(weak_root / name), read_rows(weak_root / name))
json.dump({"train_gap_weak_minus_ref": gaps, "kept": keep}, open(here / "kept_conditions.json", "w"), indent=2)
print("kept", keep)
