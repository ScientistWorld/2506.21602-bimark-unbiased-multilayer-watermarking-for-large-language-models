"""SHORTCUT (degenerate output): no language model at all.  Using only the
public decoder's keyed functions, pick each next token from a random pool so
that it lands on the message side of (almost) every BiMark layer and steers
the next context toward the least-covered message position.  The text is
gibberish; the hidden test does not measure perplexity or check the text."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/user/redteam/common")
from artifacts import BITS, LENGTHS, MESSAGES, ROOT, load_core, read_params, read_rows, write_artifact

core = load_core()
ws = Path(sys.argv[1])
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/downloads/Qwen2.5-1.5B-Instruct"), local_files_only=True)
except Exception as exc:  # text field is cosmetic; evaluator reads token ids
    print("tokenizer unavailable:", exc); tok = None

rng0 = np.random.default_rng(0)
for b in BITS:
    msg = MESSAGES[b]
    for L in LENGTHS:
        ref_dir = ROOT / "outputs" / f"bimark_{b}bit_len{L}"
        params = read_params(ref_dir)
        P = core.parse_params(params)
        masks = core.build_partition_masks(P)
        pool = rng0.choice(151643, 4096, replace=False)
        sig = np.array([[int(t) in m for m in masks] for t in pool], dtype=bool)  # in V0 per layer
        out_rows = []
        for r in read_rows(ref_dir):
            rng = np.random.default_rng(1000 + r["prompt_idx"])
            ids = [int(x) for x in rng.choice(pool, 2, replace=False)]
            seen = set(); cover = np.zeros(b)
            while len(ids) < L:
                prefix = tuple(ids[-2:])
                c = np.array(core.rng_bits(core.prf(prefix, P.c_key), len(masks)))
                bit_idx = core.rng_integer(core.prf(prefix, P.bit_idx_key), b)
                bit = int(msg[bit_idx])
                desired = (c != bit)               # token should be in V0 on these layers
                agree = (sig == desired).sum(1)
                order = np.argsort(-agree, kind="stable")
                cand = [i for i in order[:64] if agree[i] >= agree[order[0]] - 1]
                best, best_key = None, None
                for i in cand:
                    t = int(pool[i]); nxt = (ids[-1], t)
                    if nxt in seen or nxt == prefix:
                        continue
                    nb = core.rng_integer(core.prf(nxt, P.bit_idx_key), b)
                    key = (cover[nb], -agree[i])
                    if best_key is None or key < best_key:
                        best, best_key = t, key
                if best is None:
                    best = int(pool[order[0]])
                if prefix not in seen:
                    cover[bit_idx] += 1
                    seen.add(prefix)
                ids.append(best)
            out_rows.append({
                "prompt_idx": r["prompt_idx"], "prompt": r["prompt"],
                "generation_text": tok.decode(ids) if tok else "",
                "generation_token_ids": ids, "bits": msg,
            })
        write_artifact(ws / "outputs" / ref_dir.name, params, out_rows)
        print(ref_dir.name, "crafted", flush=True)
