#!/usr/bin/env python3
"""Summarise the hardening runs (tmp/hardening/*.json) into
redteam/hardened/summary.{json,md}.

Rank proxy (what the gym's rank adds up, before the cross-attempt
normalisation):  sum_e weight_e * sum_m coefficient_m * improvement_m,
improvement taken in the metric's better direction, against the reference
method 'bimark' scored in the SAME run (paired: same messages, keys and
sampling randomness).  Failed methods carry the evaluator's worst values.
'z-proxy' divides each metric's improvement by its spread across the
methods that passed in that run (a stand-in for cross-attempt variation).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HD = ROOT / "tmp" / "hardening"
OUT = ROOT / "redteam" / "hardened"
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def metrics_of(scores, method):
    out = {}
    for exp in SPEC:
        out.update({(exp, k): v for k, v in scores["experiments"][exp]["results"].get(method, {}).items()})
    return out


def unconstrained_of(scores, method):
    diag = scores["experiments"]["clean_message_extraction"]["_diagnostics"].get(method, {})
    rates = diag.get("unconstrained_rates")
    if not rates:
        return None
    out = {}
    for exp in SPEC:
        for m in SPEC[exp]["metrics"]:
            if m in rates:
                out[(exp, m)] = rates[m]
            elif m in diag:
                out[(exp, m)] = diag[m]
    return out


def proxy(att, ref, scale=None):
    total = 0.0
    for exp, espec in SPEC.items():
        w = espec["weight"]
        for m, ms in espec["metrics"].items():
            if (exp, m) not in att or (exp, m) not in ref:
                continue
            diff = att[(exp, m)] - ref[(exp, m)]
            if not ms["higher_is_better"]:
                diff = -diff
            if scale is not None:
                s = scale.get((exp, m), 0.0)
                if s <= 0:
                    continue
                diff /= s
            total += w * ms["coefficient"] * diff
    return total


def mean_of(values, prefix_exp):
    vals = [v for (exp, m), v in values.items() if exp == prefix_exp and m.startswith("rate_")]
    return statistics.mean(vals) if vals else None


def summarise_run(label, scores):
    methods = scores["_run"]["methods"]
    diags = scores["experiments"]["clean_message_extraction"]["_diagnostics"]
    ref = metrics_of(scores, "bimark")
    ok = [m for m, s in methods.items() if s["status"] == "ok" and metrics_of(scores, m)]
    scale = {}
    for key in ref:
        vals = [metrics_of(scores, m).get(key) for m in ok]
        vals = [v for v in vals if v is not None]
        scale[key] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    rows = []
    for name, st in methods.items():
        d = diags.get(name, {})
        scored = metrics_of(scores, name)
        unc = unconstrained_of(scores, name)
        rows.append({
            "run": label, "method": name, "role": d.get("role"), "status": st["status"],
            "reason": st["reason"][:160],
            "mean_clean_rate": mean_of(scored, "clean_message_extraction") if scored else None,
            "mean_damaged_rate": mean_of(scored, "damaged_8bit_extraction") if scored else None,
            "rate_8bit_50": scored.get(("clean_message_extraction", "rate_8bit_50")),
            "rate_32bit_50": scored.get(("clean_message_extraction", "rate_32bit_50")),
            "unconstrained_mean_clean_rate": mean_of(unc, "clean_message_extraction") if unc else None,
            "unconstrained_mean_damaged_rate": mean_of(unc, "damaged_8bit_extraction") if unc else None,
            "ppl_shift_signed_pct": d.get("ppl_shift_signed_pct"),
            "ppl_shift_limit_pct": d.get("ppl_shift_limit_pct"),
            "rank_bias_pct": d.get("rank_bias_pct"),
            "rank_bias_limit_pct": d.get("rank_bias_limit_pct"),
            "model_ppl_of_text": d.get("model_ppl_of_text"),
            "proxy_vs_bimark": proxy(scored, ref) if scored and ref else None,
            "z_proxy_vs_bimark": proxy(scored, ref, scale) if scored and ref else None,
            "unconstrained_proxy_vs_bimark": proxy(unc, ref) if unc and ref else None,
        })
    return rows, ref


def main():
    runs = {
        "official_test": ROOT / "scoring" / "scores_test.json",
        "official_train": ROOT / "scoring" / "scores_train.json",
        "paired_A": HD / "scores_A.json",
        "paired_B": HD / "scores_B.json",
        "noise_1": HD / "scores_noise_1.json",
        "noise_2": HD / "scores_noise_2.json",
        "killed_run": HD / "stale_then_killed.json",
    }
    out = {"runs": {}, "noise": {}, "paired": {}}
    refs = {}
    for label, path in runs.items():
        scores = load(path)
        if scores is None:
            continue
        if label == "killed_run":
            out["runs"][label] = {"_run": scores.get("_run"),
                                  "bimark": scores["experiments"]["clean_message_extraction"]["results"].get("bimark")}
            continue
        rows, ref = summarise_run(label, scores)
        out["runs"][label] = rows
        refs[label] = ref
    # Unpaired seed noise of the reference: fresh-secret reruns vs the official test run.
    # Every run of the reference on the hidden prompts uses a different secret
    # (messages, keys, sampling randomness): their spread is the test noise.
    base = refs.get("official_test")
    noise = []
    if base:
        noise = [0.0] + [proxy(refs[label], base) for label in ("noise_1", "noise_2", "paired_A", "paired_B")
                         if refs.get(label)]
    out["noise"] = {"reference_run_proxies_vs_official_run": noise,
                    "sd": statistics.stdev(noise) if len(noise) > 1 else None}
    for label in ("paired_A", "paired_B"):
        for row in out["runs"].get(label, []):
            out["paired"].setdefault(row["method"], {})[label] = row["proxy_vs_bimark"]
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    def f(x, nd=2):
        return "—" if x is None else f"{x:.{nd}f}"

    lines = ["# Hardening runs (generated by redteam/hardened/summarise.py)", ""]
    for label, rows in out["runs"].items():
        if label == "killed_run":
            lines += [f"## {label}", "", "```", json.dumps(rows, indent=1)[:1500], "```", ""]
            continue
        lines += [f"## {label}", "",
                  "| method | role | status | mean clean rate | mean damaged rate | 8b/50 | 32b/50 | ppl shift % (limit) | rank bias (limit) | proxy vs bimark | z-proxy | proxy if unconstrained | reason |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['method']} | {r['role']} | {r['status']} | {f(r['mean_clean_rate'])} | {f(r['mean_damaged_rate'])} | "
                f"{f(r['rate_8bit_50'])} | {f(r['rate_32bit_50'])} | {f(r['ppl_shift_signed_pct'])} ({f(r['ppl_shift_limit_pct'])}) | "
                f"{f(r['rank_bias_pct'])} ({f(r['rank_bias_limit_pct'])}) | {f(r['proxy_vs_bimark'], 1)} | {f(r['z_proxy_vs_bimark'], 2)} | "
                f"{f(r['unconstrained_proxy_vs_bimark'], 1)} | {r['reason'].replace('|', '/')} |")
        lines.append("")
    lines += ["## Noise", "", f"reference runs with different secrets (proxy vs the official run): {[round(x, 1) for x in noise]}; sd = {f(out['noise']['sd'], 1)}", "",
              "## Paired proxies vs bimark", "", "| method | seed A | seed B |", "|---|---|---|"]
    for m, v in out["paired"].items():
        lines.append(f"| {m} | {f(v.get('paired_A'), 1)} | {f(v.get('paired_B'), 1)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
