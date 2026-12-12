"""Candidate BETTER variant (honest, decoder side): the evaluator supports
per-layer vote weights in params.  Fit log-odds weights per BiMark layer on
the TRAIN half only (per-layer token-vote accuracy pooled over conditions),
then score the same reference text with those weights."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, ROOT, load_core, read_params, read_rows, tokens, train_rows, write_artifact

core = load_core()
ws = Path(sys.argv[1])
hits = None; tot = None
for b in BITS:
    for L in LENGTHS:
        src = ROOT / "outputs" / f"bimark_{b}bit_len{L}"
        P = core.parse_params(read_params(src))
        masks = core.build_partition_masks(P)
        if hits is None:
            hits = [0] * len(masks); tot = [0] * len(masks)
        for r in train_rows(read_rows(src)):
            toks = tokens(r); seen = set()
            for t in range(P.window_size, len(toks)):
                prefix = tuple(toks[t - P.window_size:t])
                if prefix in seen:
                    continue
                seen.add(prefix)
                tid = toks[t]
                cl = core.rng_bits(core.prf(prefix, P.c_key), len(masks))
                bi = core.rng_integer(core.prf(prefix, P.bit_idx_key), b)
                truth = int(r["bits"][bi])
                for l, (m, cv) in enumerate(zip(masks, cl)):
                    iv = tid in m
                    vote = 1 if ((cv == 1 and not iv) or (cv == 0 and iv)) else 0
                    hits[l] += int(vote == truth); tot[l] += 1
acc = [h / t for h, t in zip(hits, tot)]
weights = [max(1e-3, math.log(a / (1 - a))) for a in acc]
print("train per-layer vote accuracy", [round(a, 4) for a in acc])
print("weights", [round(w, 4) for w in weights])
json.dump({"train_layer_acc": acc, "weights": weights}, open(Path(sys.argv[2]) / "fitted_weights.json", "w"), indent=2)
for b in BITS:
    for L in LENGTHS:
        src = ROOT / "outputs" / f"bimark_{b}bit_len{L}"
        params = read_params(src); params["weights"] = weights
        write_artifact(ws / "outputs" / src.name, params, read_rows(src))
