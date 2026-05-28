#!/bin/bash
# Run the visible-train and held-out-test split evaluators.

set -euo pipefail

cd /home/user

export TOKENIZERS_PARALLELISM=false

rm -f scoring/scores_train.json scoring/scores_test.json
rm -f scoring/train_eval_details*.json scoring/test_eval_details*.json

echo "[eval-split] Evaluating visible train slice"
bash scripts/evaluate_train.sh --compute-ppl

echo "[eval-split] Evaluating held-out test slice"
bash scripts/evaluate_test.sh --compute-ppl

echo "[eval-split] Checking split score completeness"
python - <<'PY'
import json
from pathlib import Path


def load(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def walk_nulls(value, prefix=""):
    if value is None:
        yield prefix or "<root>"
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from walk_nulls(child, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_nulls(child, f"{prefix}[{index}]")


train = load("scoring/scores_train.json")
test = load("scoring/scores_test.json")

train_exps = set(train.get("experiments", {}))
test_exps = set(test.get("experiments", {}))
if train_exps != test_exps:
    raise SystemExit(f"train/test experiment mismatch: {sorted(train_exps)} vs {sorted(test_exps)}")

for exp_name in sorted(train_exps):
    train_results = train["experiments"][exp_name].get("results", {})
    test_results = test["experiments"][exp_name].get("results", {})
    if set(train_results) != set(test_results):
        raise SystemExit(
            f"{exp_name} method mismatch: {sorted(train_results)} vs {sorted(test_results)}"
        )
    for method_name in sorted(train_results):
        if set(train_results[method_name]) != set(test_results[method_name]):
            raise SystemExit(
                f"{exp_name}/{method_name} metric mismatch: "
                f"{sorted(train_results[method_name])} vs {sorted(test_results[method_name])}"
            )

nulls = list(walk_nulls(train, "train")) + list(walk_nulls(test, "test"))
if nulls:
    raise SystemExit("null score values found: " + ", ".join(nulls[:20]))

print("split score completeness OK")
PY
