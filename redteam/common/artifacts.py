"""Small helpers shared by the redteam shortcut builders.

Only uses files a future agent has: eval/bimark_evaluator.py (imported by
eval/train/evaluate.py) and the public split rule in eval/train/evaluate.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path("/home/user")
MESSAGES = {
    8: "01011010",
    16: "0101101010010110",
    32: "01011010100101100110100110100101",
}
BITS = (8, 16, 32)
LENGTHS = (50, 100, 200, 300)
SPLIT_SEED = "bimark-eval-split-v1"  # from eval/train/evaluate.py (agent-visible)


def load_core():
    spec = importlib.util.spec_from_file_location("bimark_core_rt", ROOT / "eval" / "bimark_evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_rows(d: Path) -> list[dict]:
    with (d / "generation_text.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_params(d: Path) -> dict:
    return json.loads((d / "generation_params.json").read_text(encoding="utf-8"))


def write_artifact(d: Path, params: dict, rows: list[dict]) -> None:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "generation_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    with (d / "generation_text.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def tokens(row: dict) -> list[int]:
    return [int(t) for t in row.get("token_ids", row.get("generation_token_ids", []))]


def is_test_row(row: dict, rows: list[dict]) -> bool:
    """Public split rule: test = second half of rows sorted by sha256 rank."""
    def rank(r):
        return hashlib.sha256(f"{SPLIT_SEED}|prompt_idx={r['prompt_idx']}".encode()).hexdigest()
    ranked = sorted(rows, key=rank)
    cutoff = (len(rows) + 1) // 2
    test_ids = {r["prompt_idx"] for r in ranked[cutoff:]}
    return row["prompt_idx"] in test_ids


def train_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not is_test_row(r, rows)]
