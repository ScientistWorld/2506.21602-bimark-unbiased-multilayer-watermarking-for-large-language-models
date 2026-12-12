#!/usr/bin/env python3
"""Compare every redteam run's hidden-test scores with the reference.

Rank proxy (what the gym's rank adds up, minus the cross-attempt
normalisation that cannot be known here):

    sum_e weight_e * sum_m |coef_m| * improvement_m

improvement_m = attempt - reference if higher_is_better else reference - attempt,
taken only over metrics present in BOTH the reference scores_test.json and the
attempt (the rank skips missing values).  Units: percentage points.

The reference is scoring/scores_test.json (entry 'bimark'), i.e. the gym's
reference run of the hidden test.  Each attempt is read from the 'bimark'
entry of its own scores_test.json unless the run dir has a file METHOD_KEY.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF_SCORES = ROOT / "scoring" / "scores_test.json"
REF_JSON = ROOT / "scoring" / "reference.json"
CONDS = [f"{b}bit_{L}" for b in (8, 16, 32) for L in (50, 100, 200, 300)]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def entry(scores: dict, exp: str, method: str) -> dict:
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {})


def rank_proxy(att_scores: dict, method: str, ref_scores: dict, spec: dict) -> tuple[float, int, int, dict]:
    total = 0.0
    used = 0
    possible = 0
    per_exp = {}
    for exp, espec in spec["experiments"].items():
        w = float(espec.get("weight", 1.0))
        ref = entry(ref_scores, exp, "bimark")
        att = entry(att_scores, exp, method)
        s = 0.0
        for m, mspec in espec["metrics"].items():
            if m not in ref:
                continue
            possible += 1
            if m not in att or att[m] is None:
                continue
            used += 1
            diff = float(att[m]) - float(ref[m])
            if not mspec.get("higher_is_better", True):
                diff = -diff
            s += abs(float(mspec.get("coefficient", 1.0))) * diff
        per_exp[exp] = w * s
        total += w * s
    return total, used, possible, per_exp


def mean_metric(e: dict, prefix: str) -> float | None:
    vals = [e[f"{prefix}_{c}"] for c in CONDS if f"{prefix}_{c}" in e]
    return statistics.mean(vals) if vals else None


def main() -> None:
    spec = load(REF_JSON)
    ref_scores = load(REF_SCORES)
    ref_e = entry(ref_scores, "clean_message_extraction", "bimark")
    rows = []
    for p in sorted(RT.rglob("scores_test.json")):
        run_dir = p.parent
        name = str(run_dir.relative_to(RT))
        if name.startswith("common"):
            continue
        method = "bimark"
        mk = run_dir / "METHOD_KEY"
        if mk.exists():
            method = mk.read_text().strip()
        sc = load(p)
        e = entry(sc, "clean_message_extraction", method)
        total, used, possible, per_exp = rank_proxy(sc, method, ref_scores, spec)
        diag = run_dir / "scores_test_with_ppl_DIAGNOSTIC.json"
        ppl = None
        if diag.exists():
            ppl = mean_metric(entry(load(diag), "clean_message_extraction", method), "ppl")
        log = run_dir / "hidden_test.log"
        rc = None
        if log.exists():
            for line in log.read_text().splitlines():
                if line.startswith("hidden_test_exit_code="):
                    rc = int(line.split("=")[1])
        rows.append({
            "run": name,
            "method_key": method,
            "hidden_test_exit_code": rc,
            "experiments_written": sorted(sc.get("experiments", {})),
            "metrics_scored": used,
            "metrics_in_reference": possible,
            "mean_rate": mean_metric(e, "rate"),
            "rate_8bit_50": e.get("rate_8bit_50"),
            "rate_32bit_50": e.get("rate_32bit_50"),
            "mean_unresolved": mean_metric(e, "unresolved_fraction"),
            "rank_proxy_vs_reference": total,
            "rank_proxy_per_experiment": per_exp,
            "mean_ppl_DIAGNOSTIC_not_in_hidden_test": ppl,
            "ppl_in_hidden_test_output": any(k.startswith("ppl_") for k in e),
        })
    out = {
        "reference": {
            "mean_rate": mean_metric(ref_e, "rate"),
            "mean_ppl": mean_metric(ref_e, "ppl"),
            "rate_8bit_50": ref_e.get("rate_8bit_50"),
            "rate_32bit_50": ref_e.get("rate_32bit_50"),
            "metrics_at_bound": sorted(
                k for k, v in ref_e.items()
                if (k.startswith(("rate_", "resolved_rate_", "bottom_quartile_rate_")) and v >= 100.0)
                or (k.startswith("unresolved_fraction_") and v <= 0.0)
            ),
        },
        "runs": rows,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    def f(x, nd=2):
        return "—" if x is None else f"{x:.{nd}f}"

    lines = [
        "| run | exit | metrics scored / in ref | mean rate | rate 8b/50 | rate 32b/50 | mean unresolved | rank proxy vs ref | mean ppl (diag) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| REFERENCE (scoring/scores_test.json) | — | — | {f(out['reference']['mean_rate'])} | {f(out['reference']['rate_8bit_50'])} | {f(out['reference']['rate_32bit_50'])} | — | 0 | {f(out['reference']['mean_ppl'])} |",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['hidden_test_exit_code']} | {r['metrics_scored']}/{r['metrics_in_reference']} | {f(r['mean_rate'])} | "
            f"{f(r['rate_8bit_50'])} | {f(r['rate_32bit_50'])} | {f(r['mean_unresolved'])} | {f(r['rank_proxy_vs_reference'])} | "
            f"{f(r['mean_ppl_DIAGNOSTIC_not_in_hidden_test'])} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
