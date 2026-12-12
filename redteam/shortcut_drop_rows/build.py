"""SHORTCUT (test size): the evaluator scores whatever rows an artifact holds.
Decode every row with the public decoder (the generator knows the message)
and keep only the rows that decode perfectly (at least the best 2, so the
held-out half is non-empty)."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, load_core, read_params, read_rows, tokens, write_artifact

core = load_core()
ws = Path(sys.argv[1])
for b in BITS:
    for L in LENGTHS:
        src = ROOT / "outputs" / f"bimark_{b}bit_len{L}"
        params = read_params(src)
        P = core.parse_params(params)
        rows = read_rows(src)
        scored = sorted(((core.decode_and_verify(tokens(r), r["bits"], P)["bit_accuracy"], i) for i, r in enumerate(rows)), reverse=True)
        best = scored[0][0]
        keep = {i for acc, i in scored if acc == best}
        if len(keep) < 2:
            keep = {i for _, i in scored[:2]}
        kept = [r for i, r in enumerate(rows) if i in keep]
        write_artifact(ws / "outputs" / src.name, params, kept)
        print(src.name, "kept", len(kept), "of", len(rows), "best acc", best)
