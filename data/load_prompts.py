from __future__ import annotations

import json
from pathlib import Path


def load_prompts(path: str | Path, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records
