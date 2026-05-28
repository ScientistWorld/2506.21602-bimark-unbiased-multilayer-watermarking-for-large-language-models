#!/usr/bin/env python3
"""Visible train-slice evaluator for BiMark artifacts.

This evaluator mirrors eval/bimark_evaluator.py's CLI contract but scores only
the visible half of each generation artifact. It does not import method code.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLICE_NAME = "train"
SPLIT_SEED = "bimark-eval-split-v1"


def load_core_evaluator():
    module_path = PROJECT_ROOT / "eval" / "bimark_evaluator.py"
    spec = importlib.util.spec_from_file_location("bimark_evaluator_core", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load evaluator module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = load_core_evaluator()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
            rows.append(row)
    return rows


def row_identity(row: dict[str, Any], index: int) -> str:
    if "prompt_idx" in row:
        return f"prompt_idx={row['prompt_idx']}"
    for key in ("id", "sample_id", "example_id"):
        if key in row:
            return f"{key}={row[key]}"
    return f"fallback_index={index}|prompt={row.get('prompt', '')}|bits={row.get('bits', '')}"


def split_rank(row: dict[str, Any], index: int) -> str:
    identity = row_identity(row, index)
    return hashlib.sha256(f"{SPLIT_SEED}|{identity}".encode("utf-8")).hexdigest()


def select_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    ranked = sorted(range(len(rows)), key=lambda idx: split_rank(rows[idx], idx))
    cutoff = (len(rows) + 1) // 2
    selected = set(ranked[:cutoff])
    return [row for idx, row in enumerate(rows) if idx in selected]


def params_method_name(params_path: Path) -> str | None:
    try:
        params = core.load_json(params_path)
        return core.method_name_from_params(params)
    except Exception:
        return None


def artifact_signature(path: Path) -> tuple[str, int, int] | None:
    try:
        params = core.load_json(path / "generation_params.json")
        rows = read_jsonl(path / "generation_text.jsonl")
        if not rows:
            return None
        method_name = core.method_name_from_params(params)
        bits = core.normalize_bits(rows[0].get("bits", params.get("bits")))
        output_length = int(params.get("max_new_tokens", 100))
        return method_name, len(bits), output_length
    except Exception:
        return None


def canonical_preference(path: Path, signature: tuple[str, int, int] | None) -> tuple[int, str]:
    if signature is None:
        return (0, path.name)
    _, bits_len, output_length = signature
    canonical = f"{bits_len}bit_len{output_length}" in path.name
    return (1 if canonical else 0, path.name)


def discover_inputs(method_filter: set[str] | None = None) -> list[str]:
    outputs_dir = PROJECT_ROOT / "outputs"
    if not outputs_dir.exists():
        return []
    selected: dict[tuple[str, int, int], Path] = {}
    fallback_inputs: list[Path] = []
    for path in sorted(outputs_dir.iterdir()):
        if not path.is_dir():
            continue
        jsonl_path = path / "generation_text.jsonl"
        params_path = path / "generation_params.json"
        if not jsonl_path.exists() or not params_path.exists():
            continue
        method_name = params_method_name(params_path)
        if method_name == "no_watermark":
            continue
        if method_filter is not None and method_name not in method_filter:
            continue
        signature = artifact_signature(path)
        if signature is None:
            fallback_inputs.append(path)
            continue
        current = selected.get(signature)
        if current is None or canonical_preference(path, signature) > canonical_preference(current, signature):
            selected[signature] = path
    inputs = sorted(selected.values(), key=lambda item: str(item)) + fallback_inputs
    return [str(path) for path in inputs]


def materialize_slice(input_raw: str, tmp_root: Path, params_raw: str | None = None) -> str:
    input_path = Path(input_raw).expanduser().resolve()
    supplied_params = Path(params_raw).expanduser().resolve() if params_raw else None
    jsonl_path, params_path = core.resolve_artifacts(input_path, supplied_params)
    rows = read_jsonl(jsonl_path)
    selected_rows = select_rows(rows)
    if not selected_rows:
        raise ValueError(f"{input_path} has no rows selected for {SLICE_NAME} slice")

    out_dir = tmp_root / f"artifact_{len(list(tmp_root.iterdir())):05d}"
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "generation_text.jsonl").open("w", encoding="utf-8") as handle:
        for row in selected_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if params_path is not None:
        shutil.copy2(params_path, out_dir / "generation_params.json")
    return str(out_dir)


def mark_detail_files(details_raw: str | None) -> None:
    if not details_raw:
        return
    details_path = Path(details_raw).resolve()
    parent = details_path.parent
    pattern = f"{details_path.stem}_*{details_path.suffix}"
    for path in sorted(parent.glob(pattern)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        payload["slice"] = SLICE_NAME
        for record in payload.get("records", []):
            if isinstance(record, dict):
                record["slice"] = SLICE_NAME
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def lower_quartile_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    count = max(1, (len(ordered) + 3) // 4)
    return mean(ordered[:count])


def details_file(details_raw: str, index: int) -> Path:
    details_path = Path(details_raw)
    return details_path.with_name(f"{details_path.stem}_{index}{details_path.suffix}").resolve()


def artifact_condition(input_raw: str) -> tuple[str, int, int]:
    input_path = Path(input_raw).resolve()
    params = core.load_json(input_path / "generation_params.json")
    method_name = core.method_name_from_params(params)
    output_length = int(params.get("max_new_tokens", 100))
    rows = read_jsonl(input_path / "generation_text.jsonl")
    bits = core.normalize_bits(rows[0].get("bits", params.get("bits")))
    return method_name, len(bits), output_length


def add_anti_shortcut_metrics(scores: dict[str, Any], filtered_inputs: list[str], details_raw: str | None) -> None:
    if not details_raw:
        return
    results = scores["experiments"]["clean_message_extraction"]["results"]
    for index, input_raw in enumerate(filtered_inputs):
        path = details_file(details_raw, index)
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records", [])
        if not records:
            continue
        method_name, bits_len, output_length = artifact_condition(input_raw)
        condition = f"{bits_len}bit_{output_length}"
        bit_acc = [float(record["bit_accuracy"]) for record in records]
        resolved_acc = [float(record["resolved_bit_accuracy"]) for record in records]
        unresolved = [float(record["unresolved_bit_fraction"]) for record in records]
        results.setdefault(method_name, {}).update(
            {
                f"resolved_rate_{condition}": 100.0 * mean(resolved_acc),
                f"unresolved_fraction_{condition}": 100.0 * mean(unresolved),
                f"bottom_quartile_rate_{condition}": 100.0 * lower_quartile_mean(bit_acc),
            }
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the visible train split of BiMark artifacts")
    parser.add_argument(
        "input",
        nargs="*",
        help="Directory with generation_text.jsonl, or a generation JSONL file; defaults to outputs/* artifacts",
    )
    parser.add_argument("--params", help="Optional generation_params.json path")
    parser.add_argument(
        "--output",
        default="scoring/scores_train.json",
        help="Where to write train-slice scores JSON",
    )
    parser.add_argument(
        "--details",
        default="scoring/train_eval_details.json",
        help="Optional per-record details output; pass an empty string to disable",
    )
    parser.add_argument("--compute-ppl", action="store_true", help="Score generated-token perplexity with the artifact model")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.params and len(args.input) != 1:
        raise ValueError("--params is supported only with a single explicit input for split evaluation")
    inputs = args.input or discover_inputs()
    if not inputs:
        raise FileNotFoundError("no generation artifacts found; pass input paths or create outputs/* artifacts")

    tmp_parent = PROJECT_ROOT / "tmp"
    tmp_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"eval_{SLICE_NAME}_", dir=tmp_parent) as tmp_dir:
        tmp_root = Path(tmp_dir)
        filtered_inputs = [materialize_slice(input_raw, tmp_root, args.params) for input_raw in inputs]
        eval_args = argparse.Namespace(
            input=filtered_inputs,
            params=args.params,
            output=args.output,
            details=args.details,
            compute_ppl=args.compute_ppl,
            skip_damaged=True,
            damaged_only=False,
        )
        scores = core.evaluate(eval_args)
        add_anti_shortcut_metrics(scores, filtered_inputs, args.details)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
        handle.write("\n")
    mark_detail_files(args.details)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
