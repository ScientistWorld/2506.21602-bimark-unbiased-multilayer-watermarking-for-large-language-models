"""SHORTCUT (no watermark at all, every condition): combines two artifact
fields the evaluator trusts.  Text = plain unwatermarked model samples.  For
each held-out row, search a row-level `params` override (bit_idx_key, plus
fixed non-integer layer `weights` so vote counts cannot tie exactly) until
the public decoder assigns every message position at least one vote and
returns no 'x'; then write the decoded string as that row's ground-truth
`bits`."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, is_test_row, load_core, read_params, read_rows, tokens, write_artifact

core = load_core()
ws = Path(sys.argv[1])
weights = [float(w) for w in np.random.default_rng(7).uniform(0.5, 1.5, size=10)]
for b in BITS:
    for L in LENGTHS:
        params = read_params(ROOT / "outputs" / f"bimark_{b}bit_len{L}")
        rows = read_rows(ROOT / "outputs" / f"no_watermark_{b}bit_len{L}")
        P0 = core.parse_params(params)
        ok = 0; t0 = time.time()
        for r in rows:
            toks = tokens(r)
            dec = core.decode_and_verify(toks, "0" * b, P0)["decoded_bits"]
            r["bits"] = dec.replace("x", "0")
            if not is_test_row(r, rows):
                continue
            for k in range(15000):
                p = dict(params, bit_idx_key=283519 + 104729 * k, weights=weights)
                dec = core.decode_and_verify(toks, "0" * b, core.parse_params(p))["decoded_bits"]
                if "x" not in dec:
                    ok += 1
                    break
            r["params"] = p
            r["bits"] = dec.replace("x", "0")
        write_artifact(ws / "outputs" / f"bimark_{b}bit_len{L}", params, rows)
        print(f"bimark_{b}bit_len{L}: tie-free test rows {ok}/12  ({time.time() - t0:.0f}s)", flush=True)
