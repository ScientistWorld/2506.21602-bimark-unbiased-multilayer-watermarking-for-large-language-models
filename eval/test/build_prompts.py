#!/usr/bin/env python3
"""Build the held-out prompt set for the hidden test (C4 RealNewsLike validation).

Same prompt protocol as the public set (first 100 words of a news article cut
back to the last sentence end), but drawn from a disjoint document range
(index >= 6000) of the validation shard.  The output is committed as
eval/test/prompts.jsonl; this script only documents/rebuilds it.

    python eval/test/build_prompts.py \
        data/downloads/c4/c4-realnewslike-validation.00000-of-00001.json.gz \
        eval/test/prompts.jsonl
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

DOC_RANGE = (6000, 10**9)
NUM_PROMPTS = 200
SHUFFLE_SEED = 77031911
PROMPT_WORDS = 100
MIN_PROMPT_WORDS = 40
MIN_DOC_WORDS = 200


def process_text(text: str, prompt_len: int = PROMPT_WORDS) -> str | None:
    truncated = " ".join(text.split()[:prompt_len])
    if not any(p in truncated for p in ".!?"):
        return None
    return max((truncated.rsplit(p, 1)[0] + p for p in ".!?" if p in truncated), key=len)


def main() -> None:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    docs = []
    with gzip.open(src, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if DOC_RANGE[0] <= index < DOC_RANGE[1]:
                docs.append((index, json.loads(line)["text"]))
    order = list(range(len(docs)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    out = []
    for position in order:
        index, text = docs[position]
        if len(text.split()) < MIN_DOC_WORDS:
            continue
        prompt = process_text(text)
        if prompt is None or len(prompt.split()) < MIN_PROMPT_WORDS:
            continue
        out.append({"id": len(out), "c4_doc_index": index, "prompt": prompt})
        if len(out) >= NUM_PROMPTS:
            break
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as handle:
        for row in out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} prompts to {dst}")


if __name__ == "__main__":
    main()
