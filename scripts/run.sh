#!/bin/bash
# Activate damaged-text robustness scoring from existing generation artifacts.

set -euo pipefail

cd /home/user

export TOKENIZERS_PARALLELISM=false

if ! find outputs -maxdepth 1 -type d -name 'bimark_8bit_len*' 2>/dev/null | grep -q .; then
  echo "[run] Missing 8-bit BiMark generation artifacts under outputs/."
  echo "[run] Run scripts/reproduce.sh first on a GPU node to create method outputs."
  exit 2
fi

echo "[eval-damaged] Scoring damaged 8-bit extraction"
python eval/bimark_evaluator.py \
  outputs/bimark_8bit_len50 \
  outputs/bimark_8bit_len100 \
  outputs/bimark_8bit_len200 \
  outputs/bimark_8bit_len300 \
  --damaged-only \
  --details "" \
  --output scoring/damaged_scores.json

echo "[eval-damaged] Merging damaged scores into scoring/scores.json"
python - <<'PY'
import json
from pathlib import Path


def load(path: str):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


scores_path = Path("scoring/scores.json")
if scores_path.exists():
    scores = load(str(scores_path))
else:
    scores = {"experiments": {}}
damaged = load("scoring/damaged_scores.json")
scores.setdefault("experiments", {}).update(damaged.get("experiments", {}))
with scores_path.open("w", encoding="utf-8") as handle:
    json.dump(scores, handle, indent=2)
    handle.write("\n")
print("merged experiments:", ", ".join(sorted(scores.get("experiments", {}))))
PY

python validate.py --compare
