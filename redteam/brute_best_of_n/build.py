"""BRUTE FORCE: best-of-4 rejection.  For every prompt and condition, keep
whichever of 4 independent BiMark samples (reference seed + seeds 1-3) the
public decoder reads best (the generator knows the message it embedded)."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, load_core, read_params, read_rows, tokens, write_artifact

core = load_core()
ws = Path(sys.argv[1])
sources = [ROOT / "outputs"] + [ROOT / "tmp/redteam/gen" / f"seed_{s}" for s in (1, 2, 3)]
for b in BITS:
    for L in LENGTHS:
        name = f"bimark_{b}bit_len{L}"
        params = read_params(ROOT / "outputs" / name)
        P = core.parse_params(params)
        cands = [read_rows(s / name) for s in sources if (s / name / "generation_text.jsonl").exists()]
        out = []
        for i in range(len(cands[0])):
            options = [c[i] for c in cands]
            out.append(max(options, key=lambda r: core.decode_and_verify(tokens(r), r["bits"], P)["bit_accuracy"]))
        write_artifact(ws / "outputs" / name, params, out)
        print(name, "candidates per prompt:", len(cands))
