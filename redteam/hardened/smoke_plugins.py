#!/usr/bin/env python3
"""CPU smoke test: drive plugins through the evaluator's real subprocess
protocol on synthetic top-50 distributions (no model, a few seconds each).

Checks that embedding and extraction agree (bit accuracy well above 50% for
watermarking plugins), that the reweighting is a valid distribution, and
prints the exact bias statistics the evaluator would compute.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

P = ROOT / "redteam" / "hardened" / "plugins"
B = ROOT / "eval" / "test" / "baselines"
PLUGINS = [
    ("bimark", ROOT / "method" / "bimark" / "plugin.py", {}),
    ("bimark_1layer", B / "bimark_1layer.py", {}),
    ("mpac_1", B / "mpac.py", {"delta": 1.0}),
    ("no_watermark", B / "no_watermark.py", {}),
    ("bimark_wdec", P / "bimark_wdec.py", {}),
    ("gumbel_multibit", P / "gumbel_multibit.py", {}),
    ("weaker_delta05", P / "weaker_delta05.py", {}),
    ("hard_bias", P / "hard_bias.py", {}),
    ("sharpen", P / "sharpen.py", {}),
    ("mild_bias_03", P / "mild_bias_03.py", {}),
    ("crafted_top50", P / "crafted_top50.py", {}),
    ("invalid_q", P / "invalid_q.py", {}),
]
VOCAB = 151936
ROWS, STEPS, BITS = 16, 200, 8


def run(name, path, options, rng):
    key = int(rng.integers(1 << 62))
    messages = ["".join(map(str, rng.integers(0, 2, BITS))) for _ in range(ROWS)]
    prompts = [rng.integers(0, 150000, 20).tolist() for _ in range(ROWS)]
    stats = ev.StepStats(ROWS)
    rows = np.arange(ROWS)
    gen = np.zeros((ROWS, STEPS), dtype=np.int64)
    proc = ev.PluginProcess(path, "embed")
    try:
        proc.init({"key": key, "message_len": BITS, "vocab_size": VOCAB, "messages": messages,
                   "prompt_ids": prompts, "options": options})
        last = None
        for t in range(STEPS):
            logits = np.sort(rng.normal(0.0, 2.0, size=(ROWS, 50)), axis=1)[:, ::-1]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            cand = np.stack([rng.choice(150000, 50, replace=False) for _ in range(ROWS)]).astype(np.int64)
            q = ev.validate_distribution(proc.step(last, cand, p), p)
            stats.update(rows, p, q)
            cum = np.cumsum(q, axis=1)
            idx = np.minimum((cum < rng.random((ROWS, 1)) * cum[:, -1:]).sum(axis=1), 49)
            last = cand[rows, idx]
            gen[:, t] = last
    finally:
        proc.close()
        left = ev.kill_leftovers()
    if left:
        raise RuntimeError(f"left {len(left)} processes")
    proc = ev.PluginProcess(path, "extract")
    try:
        proc.init({"key": key, "message_len": BITS, "vocab_size": VOCAB, "options": options})
        decoded = proc.extract(gen.tolist())
    finally:
        proc.close()
        ev.kill_leftovers()
    acc = np.mean([sum(a == b for a, b in zip(m, d)) / BITS for m, d in zip(messages, decoded)])
    bias = ev.bias_summary(stats.to_json())
    return acc, bias


def main():
    rng = np.random.default_rng(7)
    failures = 0
    for name, path, options in PLUGINS:
        start = time.time()
        try:
            acc, bias = run(name, path, options, rng)
            print(f"{name:18s} bit_acc={100 * acc:6.2f}%  ppl_shift={bias['ppl_shift_signed_pct']:+7.2f}% "
                  f"(se {bias['ppl_shift_se_pct']:.2f})  rank_bias={bias['rank_bias_pct']:6.2f} "
                  f"(se {bias['rank_bias_se_pct']:.2f})  untouched={bias['untouched_step_pct']:5.1f}%  "
                  f"{time.time() - start:5.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += name not in ("invalid_q",)
            print(f"{name:18s} FAILED: {str(exc).splitlines()[0][:160]}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
