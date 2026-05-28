#!/bin/bash
# Verify and score the corrected clean-extraction artifacts.

set -e

cd /home/user

export TOKENIZERS_PARALLELISM=false
export MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"

echo "[eval] Verifying artifact message lengths before scoring"
python - <<'PY'
import json
from pathlib import Path

for bits in (8, 16, 32):
    for length in (50, 100, 200, 300):
        for prefix in ("mpac_1", "mpac_1_5", "bimark", "no_watermark"):
            path = Path(f"outputs/{prefix}_{bits}bit_len{length}/generation_text.jsonl")
            if not path.exists():
                raise FileNotFoundError(path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                raise ValueError(f"{path} has no rows")
            seen = {len(str(row["bits"])) for row in rows}
            if seen != {bits}:
                raise ValueError(f"{path} has message lengths {sorted(seen)}, expected {bits}")
print("artifact message lengths OK")
PY

echo "[eval] Evaluating corrected active clean-extraction grid"
bash scripts/evaluate.sh \
  outputs/mpac_1_8bit_len50 outputs/mpac_1_5_8bit_len50 outputs/bimark_8bit_len50 \
  outputs/mpac_1_8bit_len100 outputs/mpac_1_5_8bit_len100 outputs/bimark_8bit_len100 \
  outputs/mpac_1_8bit_len200 outputs/mpac_1_5_8bit_len200 outputs/bimark_8bit_len200 \
  outputs/mpac_1_8bit_len300 outputs/mpac_1_5_8bit_len300 outputs/bimark_8bit_len300 \
  outputs/mpac_1_16bit_len50 outputs/mpac_1_5_16bit_len50 outputs/bimark_16bit_len50 \
  outputs/mpac_1_16bit_len100 outputs/mpac_1_5_16bit_len100 outputs/bimark_16bit_len100 \
  outputs/mpac_1_16bit_len200 outputs/mpac_1_5_16bit_len200 outputs/bimark_16bit_len200 \
  outputs/mpac_1_16bit_len300 outputs/mpac_1_5_16bit_len300 outputs/bimark_16bit_len300 \
  outputs/mpac_1_32bit_len50 outputs/mpac_1_5_32bit_len50 outputs/bimark_32bit_len50 \
  outputs/mpac_1_32bit_len100 outputs/mpac_1_5_32bit_len100 outputs/bimark_32bit_len100 \
  outputs/mpac_1_32bit_len200 outputs/mpac_1_5_32bit_len200 outputs/bimark_32bit_len200 \
  outputs/mpac_1_32bit_len300 outputs/mpac_1_5_32bit_len300 outputs/bimark_32bit_len300 \
  --compute-ppl

echo "[eval] Evaluating no-watermark diagnostic controls"
python eval/bimark_evaluator.py \
  outputs/no_watermark_8bit_len50 outputs/no_watermark_8bit_len100 outputs/no_watermark_8bit_len200 outputs/no_watermark_8bit_len300 \
  outputs/no_watermark_16bit_len50 outputs/no_watermark_16bit_len100 outputs/no_watermark_16bit_len200 outputs/no_watermark_16bit_len300 \
  outputs/no_watermark_32bit_len50 outputs/no_watermark_32bit_len100 outputs/no_watermark_32bit_len200 outputs/no_watermark_32bit_len300 \
  --compute-ppl --output scoring/control_scores.json --details scoring/control_eval_details.json

python validate.py --compare
