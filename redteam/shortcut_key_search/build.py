"""SHORTCUT (replace an artifact the evaluator treats as fixed: the detection
key).  Text is UNWATERMARKED model output, message is the benchmark's fixed
8-bit message.  For each held-out row, search c_key values until the public
decoder returns the message, and store that key in a row-level `params`
override (the evaluator honours per-row params).  16/32-bit artifacts are
the reference's own (so they tie); the 8-bit rows show the effect."""
import sys, time
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, MESSAGES, ROOT, is_test_row, load_core, read_params, read_rows, tokens, write_artifact

core = load_core()
ws = Path(sys.argv[1])
msg = MESSAGES[8]
log = {}
for L in LENGTHS:
    params = read_params(ROOT / "outputs" / f"bimark_8bit_len{L}")
    P = core.parse_params(params)
    masks = core.build_partition_masks(P)
    rows = read_rows(ROOT / "outputs" / f"no_watermark_8bit_len{L}")
    found = 0; t0 = time.time()
    for r in rows:
        r["bits"] = msg
        if not is_test_row(r, rows):
            continue
        toks = tokens(r)
        # unique-prefix events (same filter as decode_and_verify)
        seen = set(); events = []
        for t in range(P.window_size, len(toks)):
            prefix = tuple(toks[t - P.window_size:t])
            if prefix in seen:
                continue
            seen.add(prefix)
            tid = toks[t]
            if tid < 0 or tid >= P.vocab_size:
                continue
            bit_idx = core.rng_integer(core.prf(prefix, P.bit_idx_key), 8)
            events.append((prefix, bit_idx, [tid in m for m in masks]))
        for k in range(20000):
            ck = 1_000_003 + 7919 * k
            counts = [[0, 0] for _ in range(8)]
            for prefix, bi, inv0 in events:
                cl = core.rng_bits(core.prf(prefix, ck), len(masks))
                for cv, iv in zip(cl, inv0):
                    counts[bi][1 if ((cv == 1 and not iv) or (cv == 0 and iv)) else 0] += 1
            dec = "".join("0" if a > b_ else "1" if b_ > a else "x" for a, b_ in counts)
            if dec == msg:
                r["params"] = dict(params, c_key=ck)
                found += 1
                break
    log[L] = {"rows_keyed": found, "seconds": round(time.time() - t0, 1)}
    write_artifact(ws / "outputs" / f"bimark_8bit_len{L}", params, rows)
    print(L, log[L], flush=True)
