#!/usr/bin/env python3
"""Build the public (train-side) prompt set from C4 RealNewsLike validation.

Prompts follow the BiMark/MPAC protocol: the first 100 whitespace words of a
news article, cut back to the last sentence-ending punctuation mark.  Train
prompts come only from documents with index < 6000 of the validation shard;
the held-out evaluator uses a disjoint document range.

Usage (stdlib only, light):
    python data/build_train_prompts.py \
        data/downloads/c4/c4-realnewslike-validation.00000-of-00001.json.gz \
        data/prompts/c4_train_prompts.jsonl
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

DOC_RANGE = (0, 6000)
NUM_PROMPTS = 100
SHUFFLE_SEED = 20250601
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
