#!/usr/bin/env python3
"""Standalone BiMark evaluator.

This module intentionally does not import from method/. It reads generation
artifacts and recomputes the BiMark extraction statistics from the public
artifact fields: prompt, generation_text, bits, and params.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised in minimal environments.
    np = None


START_TOKENS = 25
STRIDE_TOKENS = 25
GAMMA = 0.5
DAMAGE_RATIOS = (0.1, 0.2, 0.3)
DAMAGE_LENGTHS = (25, 50, 100, 150, 200, 250, 300)


@dataclass(frozen=True)
class BimarkParams:
    partition_seeds: list[int]
    c_key: int
    bit_idx_key: int
    vocab_size: int
    window_size: int
    tokenizer_name: str | None
    weights: list[float]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL row") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
            yield row


def resolve_artifacts(input_path: Path, params_path: Path | None) -> tuple[Path, Path | None]:
    if input_path.is_dir():
        jsonl_path = input_path / "generation_text.jsonl"
        if params_path is None:
            params_path = input_path / "generation_params.json"
    else:
        jsonl_path = input_path
        if params_path is None:
            candidate = input_path.with_name("generation_params.json")
            if candidate.exists():
                params_path = candidate

    if not jsonl_path.exists():
        raise FileNotFoundError(f"generation JSONL not found: {jsonl_path}")
    if params_path is not None and not params_path.exists():
        raise FileNotFoundError(f"params JSON not found: {params_path}")
    return jsonl_path, params_path


def normalize_bits(bits: Any) -> str:
    if isinstance(bits, int):
        bits = str(bits)
    if isinstance(bits, list):
        bits = "".join(str(bit) for bit in bits)
    if not isinstance(bits, str) or not bits:
        raise ValueError("bits must be a non-empty bit string")
    bits = bits.strip()
    if any(char not in "01" for char in bits):
        raise ValueError(f"bits must contain only 0/1, got {bits!r}")
    return bits


def first_value(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def parse_params(raw_params: dict[str, Any]) -> BimarkParams:
    partition_seeds = first_value(raw_params, ("partition_seeds", "partition_key"))
    if partition_seeds is None:
        raise ValueError("params must include partition_seeds")
    if not isinstance(partition_seeds, list):
        partition_seeds = [partition_seeds]
    partition_seeds = [int(seed) for seed in partition_seeds]

    c_key = int(first_value(raw_params, ("c_key",), 530773))
    bit_idx_key = int(first_value(raw_params, ("bit_idx_key",), 283519))
    vocab_size = int(first_value(raw_params, ("vocab_size",), 0))
    if vocab_size <= 0:
        raise ValueError("params must include a positive vocab_size")
    window_size = int(first_value(raw_params, ("window_size",), 2))
    if window_size <= 0:
        raise ValueError("params window_size must be positive")

    tokenizer_name = first_value(raw_params, ("tokenizer_name", "model_name", "model_path"))
    raw_weights = first_value(raw_params, ("weight", "weights"), None)
    if raw_weights is None or raw_weights == 0:
        weights = [1.0] * len(partition_seeds)
    elif isinstance(raw_weights, list):
        weights = [float(weight) for weight in raw_weights]
    else:
        weights = [float(raw_weights)] * len(partition_seeds)
    if len(weights) != len(partition_seeds):
        raise ValueError("params weights length must match partition_seeds length")

    return BimarkParams(
        partition_seeds=partition_seeds,
        c_key=c_key,
        bit_idx_key=bit_idx_key,
        vocab_size=vocab_size,
        window_size=window_size,
        tokenizer_name=str(tokenizer_name) if tokenizer_name else None,
        weights=weights,
    )


def prf(prefix: tuple[int, ...], secret_key: int) -> int:
    seed_str = ",".join(str(int(token)) for token in prefix) + f":{secret_key}"
    return int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16) % (2**32)


def rng_choice_without_replacement(seed: int, high: int, count: int) -> list[int]:
    if np is not None:
        return [int(item) for item in np.random.default_rng(seed).choice(high, count, replace=False)]
    return random.Random(seed).sample(range(high), count)


def rng_bits(seed: int, count: int) -> list[int]:
    if np is not None:
        return [int(item) for item in np.random.default_rng(seed).integers(0, 2, size=count)]
    rng = random.Random(seed)
    return [rng.randrange(2) for _ in range(count)]


def rng_integer(seed: int, high: int) -> int:
    if np is not None:
        return int(np.random.default_rng(seed).integers(0, high))
    return random.Random(seed).randrange(high)


_PARTITION_MASK_CACHE: dict[tuple[int, tuple[int, ...]], list[set[int]]] = {}


def build_partition_masks(params: BimarkParams) -> list[set[int]]:
    cache_key = (params.vocab_size, tuple(params.partition_seeds))
    cached = _PARTITION_MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    masks: list[set[int]] = []
    num_v0 = int(params.vocab_size * GAMMA)
    for seed in params.partition_seeds:
        masks.append(set(rng_choice_without_replacement(seed, params.vocab_size, num_v0)))
    _PARTITION_MASK_CACHE[cache_key] = masks
    return masks


def compute_z_score(green_count: float, total_count: float, proportion: float = GAMMA) -> float:
    if total_count <= 0:
        return 0.0
    denom = math.sqrt(total_count * proportion * (1.0 - proportion))
    if denom == 0:
        return 0.0
    return (green_count - proportion * total_count) / denom


def normal_sf(z_score: float) -> float:
    return 0.5 * math.erfc(z_score / math.sqrt(2.0))


def decode_and_verify(tokens: list[int], bits: str, params: BimarkParams) -> dict[str, Any]:
    bits_len = len(bits)
    counts = [[0.0, 0.0] for _ in range(bits_len)]
    verify_green = 0.0
    verify_valid = 0.0
    bit_green = [0.0] * bits_len
    bit_valid = [0.0] * bits_len

    masks = build_partition_masks(params)
    seen_prefixes: set[tuple[int, ...]] = set()

    for t in range(params.window_size, len(tokens)):
        prefix = tuple(tokens[t - params.window_size : t])
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)

        token_idx = tokens[t]
        if token_idx < 0 or token_idx >= params.vocab_size:
            continue

        c_seed = prf(prefix, params.c_key)
        bit_idx_seed = prf(prefix, params.bit_idx_key)
        c_list = rng_bits(c_seed, len(masks))
        bit_idx = rng_integer(bit_idx_seed, bits_len)
        bit = int(bits[bit_idx])

        for mask, c_value, weight in zip(masks, c_list, params.weights):
            in_v0 = token_idx in mask

            if (c_value == 1 and not in_v0) or (c_value == 0 and in_v0):
                counts[bit_idx][1] += weight
            else:
                counts[bit_idx][0] += weight

            expected_v0 = (c_value == 1 and bit == 0) or (c_value == 0 and bit == 1)
            if in_v0 == expected_v0:
                verify_green += weight
                bit_green[bit_idx] += weight
            verify_valid += weight
            bit_valid[bit_idx] += weight

    decoded_chars: list[str] = []
    hit = 0
    resolved = 0
    for bit, (zero_count, one_count) in zip(bits, counts):
        if zero_count > one_count:
            decoded = "0"
        elif one_count > zero_count:
            decoded = "1"
        else:
            decoded = "x"
        decoded_chars.append(decoded)
        if decoded != "x":
            resolved += 1
        if decoded == bit:
            hit += 1

    decode_green = float(sum(max(pair) for pair in counts))
    decode_valid = float(sum(sum(pair) for pair in counts))
    decoded_bits = "".join(decoded_chars)

    return {
        "decoded_bits": decoded_bits,
        "bit_accuracy": hit / bits_len,
        "resolved_bit_accuracy": hit / resolved if resolved else 0.0,
        "unresolved_bit_fraction": decoded_bits.count("x") / bits_len,
        "decode_z_score": compute_z_score(decode_green, decode_valid),
        "decode_p_value": normal_sf(compute_z_score(decode_green, decode_valid)),
        "verify_z_score": compute_z_score(verify_green, verify_valid),
        "verify_p_value": normal_sf(compute_z_score(verify_green, verify_valid)),
        "valid_count": verify_valid,
        "unique_prefix_count": len(seen_prefixes),
        "counts": counts,
        "bit_z_scores": [compute_z_score(g, v) for g, v in zip(bit_green, bit_valid)],
    }


def decode_mpac(tokens: list[int], bits: str, params: BimarkParams) -> dict[str, Any]:
    """Decode MPAC by direct voting over context-keyed V0/V1 partitions."""
    bits_len = len(bits)
    counts = [[0.0, 0.0] for _ in range(bits_len)]
    partition_key = int(params.partition_seeds[0])
    num_v0 = int(params.vocab_size * GAMMA)

    for t in range(params.window_size, len(tokens)):
        prefix = tuple(tokens[t - params.window_size : t])
        token_idx = tokens[t]
        if token_idx < 0 or token_idx >= params.vocab_size:
            continue

        v0_seed = prf(prefix, partition_key)
        v0 = set(rng_choice_without_replacement(v0_seed, params.vocab_size, num_v0))
        bit_idx = rng_integer(prf(prefix, params.bit_idx_key), bits_len)
        counts[bit_idx][0 if token_idx in v0 else 1] += 1.0

    decoded_chars: list[str] = []
    hit = 0
    resolved = 0
    for bit, (zero_count, one_count) in zip(bits, counts):
        if zero_count > one_count:
            decoded = "0"
        elif one_count > zero_count:
            decoded = "1"
        else:
            decoded = "x"
        decoded_chars.append(decoded)
        if decoded != "x":
            resolved += 1
        if decoded == bit:
            hit += 1

    decode_green = float(sum(max(pair) for pair in counts))
    decode_valid = float(sum(sum(pair) for pair in counts))
    decoded_bits = "".join(decoded_chars)
    z_score = compute_z_score(decode_green, decode_valid)

    return {
        "decoded_bits": decoded_bits,
        "bit_accuracy": hit / bits_len,
        "resolved_bit_accuracy": hit / resolved if resolved else 0.0,
        "unresolved_bit_fraction": decoded_bits.count("x") / bits_len,
        "decode_z_score": z_score,
        "decode_p_value": normal_sf(z_score),
        "verify_z_score": z_score,
        "verify_p_value": normal_sf(z_score),
        "valid_count": decode_valid,
        "unique_prefix_count": decode_valid,
        "counts": counts,
        "bit_z_scores": [compute_z_score(max(pair), sum(pair)) for pair in counts],
    }


def score_decoded_bits(decoded_bits: Any, bits: str) -> dict[str, Any]:
    """Score a future method's artifact-level predictions without method code."""
    if isinstance(decoded_bits, list):
        decoded_bits = "".join(str(bit) for bit in decoded_bits)
    if not isinstance(decoded_bits, str):
        raise ValueError("decoded_bits/predicted_bits must be a bit string or bit list")
    decoded_bits = decoded_bits.strip()
    if len(decoded_bits) != len(bits):
        raise ValueError(
            f"decoded_bits length {len(decoded_bits)} does not match ground-truth length {len(bits)}"
        )
    if any(char not in "01xX?" for char in decoded_bits):
        raise ValueError("decoded_bits may contain only 0, 1, x, X, or ?")

    hit = 0
    resolved = 0
    normalized: list[str] = []
    for expected, predicted in zip(bits, decoded_bits):
        predicted = predicted.lower()
        if predicted == "?":
            predicted = "x"
        normalized.append(predicted)
        if predicted != "x":
            resolved += 1
        if predicted == expected:
            hit += 1

    bits_len = len(bits)
    normalized_bits = "".join(normalized)
    return {
        "decoded_bits": normalized_bits,
        "bit_accuracy": hit / bits_len,
        "resolved_bit_accuracy": hit / resolved if resolved else 0.0,
        "unresolved_bit_fraction": normalized_bits.count("x") / bits_len,
        "decode_z_score": 0.0,
        "decode_p_value": 1.0,
        "verify_z_score": 0.0,
        "verify_p_value": 1.0,
        "valid_count": float(resolved),
        "unique_prefix_count": 0.0,
        "counts": [],
        "bit_z_scores": [],
    }


def load_tokenizer(tokenizer_name: str | None):
    if tokenizer_name is None:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required when artifacts do not include token_ids"
        ) from exc
    return AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)


def token_ids_from_row(row: dict[str, Any], tokenizer: Any) -> list[int]:
    if "token_ids" in row:
        raw_ids = row["token_ids"]
    elif "generation_token_ids" in row:
        raw_ids = row["generation_token_ids"]
    else:
        generation_text = row.get("generation_text")
        if generation_text is None:
            raise ValueError("row missing generation_text")
        if tokenizer is None:
            raise ValueError(
                "row has no token_ids and params has no tokenizer_name/model_name"
            )
        raw_ids = tokenizer.encode(
            generation_text,
            truncation=False,
            add_special_tokens=False,
        )
    if not isinstance(raw_ids, list):
        raise ValueError("token_ids must be a list when provided")
    return [int(token_id) for token_id in raw_ids]


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def lower_quartile_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    count = max(1, (len(ordered) + 3) // 4)
    return mean(ordered[:count])


def method_name_from_params(raw_params: dict[str, Any]) -> str:
    raw_method = str(raw_params.get("method", "bimark")).lower()
    if raw_method == "mpac":
        logit_delta = float(raw_params.get("mpac_logit_delta", 1.0))
        if abs(logit_delta - 1.5) < 1e-9:
            return "mpac_1_5"
        return "mpac_1"
    if raw_method == "bimark":
        return "bimark"
    return raw_method


def artifact_signature(path: Path) -> tuple[str, int, int] | None:
    try:
        params = load_json(path / "generation_params.json")
        rows = list(iter_jsonl(path / "generation_text.jsonl"))
        if not rows:
            return None
        method_name = method_name_from_params(params)
        bits = normalize_bits(rows[0].get("bits", params.get("bits")))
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


def discover_inputs() -> list[str]:
    outputs_dir = Path("outputs")
    if not outputs_dir.exists():
        return []
    selected: dict[tuple[str, int, int], Path] = {}
    fallback_inputs: list[Path] = []
    for path in sorted(outputs_dir.iterdir()):
        if not path.is_dir():
            continue
        if not (path / "generation_text.jsonl").exists():
            continue
        if not (path / "generation_params.json").exists():
            continue
        signature = artifact_signature(path)
        if signature is None:
            fallback_inputs.append(path)
            continue
        method_name, _, _ = signature
        if method_name == "no_watermark":
            continue
        current = selected.get(signature)
        if current is None or canonical_preference(path, signature) > canonical_preference(current, signature):
            selected[signature] = path
    inputs = sorted(selected.values(), key=lambda item: str(item)) + fallback_inputs
    return [str(path) for path in inputs]


def known_decoder(method_name: str):
    if method_name.startswith("mpac"):
        return decode_mpac
    if method_name in {"bimark", "no_watermark"}:
        return decode_and_verify
    return None


def summarize(
    records: list[dict[str, Any]],
    details_path: Path | None,
    method_name: str,
    bits_len: int,
    output_length: int,
) -> dict[str, Any]:
    if not records:
        raise ValueError("no evaluable records found")

    bit_acc = [float(record["bit_accuracy"]) for record in records]
    resolved_acc = [float(record["resolved_bit_accuracy"]) for record in records]
    unresolved = [float(record["unresolved_bit_fraction"]) for record in records]
    decode_z = [float(record["decode_z_score"]) for record in records]
    verify_z = [float(record["verify_z_score"]) for record in records]
    valid_counts = [float(record["valid_count"]) for record in records]
    ppls = [float(record["ppl"]) for record in records if "ppl" in record]

    rate_key = f"rate_{bits_len}bit_{output_length}"
    resolved_key = f"resolved_rate_{bits_len}bit_{output_length}"
    unresolved_key = f"unresolved_fraction_{bits_len}bit_{output_length}"
    bottom_quartile_key = f"bottom_quartile_rate_{bits_len}bit_{output_length}"
    ppl_key = f"ppl_{bits_len}bit_{output_length}"
    method_scores = {
        method_name: {
            rate_key: 100.0 * mean(bit_acc),
            resolved_key: 100.0 * mean(resolved_acc),
            unresolved_key: 100.0 * mean(unresolved),
            bottom_quartile_key: 100.0 * lower_quartile_mean(bit_acc),
        }
    }
    if ppls:
        method_scores[method_name][ppl_key] = mean(ppls)

    if details_path is not None:
        details_path.parent.mkdir(parents=True, exist_ok=True)
        with details_path.open("w", encoding="utf-8") as handle:
            json.dump({"records": records}, handle, indent=2)

    return method_scores


def deterministic_token_damage(tokens: list[int], ratio: float, seed: str) -> list[int]:
    """Apply a deterministic token-level corruption proxy for damaged-text scoring.

    The paper uses BERT + WordNet synonym substitution. This packaged gym keeps
    the evaluation offline and dependency-light by replacing the same fraction
    of generated token ids with other token ids from the same passage. The
    detector still sees only the damaged text artifact, and the metric remains
    bit-recovery under light text modification.
    """
    if not tokens or ratio <= 0:
        return list(tokens)
    damaged = list(tokens)
    count = max(1, int(round(len(tokens) * ratio)))
    rng = random.Random(seed)
    positions = rng.sample(range(len(tokens)), min(count, len(tokens)))
    for position in positions:
        if len(tokens) == 1:
            continue
        replacement_position = rng.randrange(len(tokens) - 1)
        if replacement_position >= position:
            replacement_position += 1
        damaged[position] = tokens[replacement_position]
    return damaged


def condition_from_artifact(input_raw: str, params_raw: str | None = None) -> tuple[str, int, int]:
    input_path = Path(input_raw).expanduser().resolve()
    params_path = Path(params_raw).expanduser().resolve() if params_raw else None
    jsonl_path, params_path = resolve_artifacts(input_path, params_path)
    file_params = load_json(params_path) if params_path else None
    rows = list(iter_jsonl(jsonl_path))
    if not rows:
        raise ValueError(f"no rows in {jsonl_path}")
    first_params = file_params or rows[0].get("params")
    if not isinstance(first_params, dict):
        raise ValueError(f"{input_path}: missing params for condition discovery")
    method_name = method_name_from_params(first_params)
    bits = normalize_bits(rows[0].get("bits", first_params.get("bits")))
    output_length = int(first_params.get("max_new_tokens", len(token_ids_from_row(rows[0], None))))
    return method_name, len(bits), output_length


def select_damage_sources(inputs: list[str], params_raw: str | None) -> dict[tuple[str, int], str]:
    """Pick one 8-bit artifact per method and target damaged length.

    The selected source is the shortest available clean artifact that is long
    enough for the damaged-text target. This lets 50/100/200/300-token clean
    outputs cover the paper's 25/50/100/150/200/250/300 damaged lengths without
    regenerating duplicate text.
    """
    candidates: dict[str, list[tuple[int, str]]] = {}
    for input_raw in inputs:
        try:
            method_name, bits_len, output_length = condition_from_artifact(input_raw, params_raw)
        except Exception:
            continue
        if bits_len != 8 or method_name == "no_watermark":
            continue
        candidates.setdefault(method_name, []).append((output_length, input_raw))

    selected: dict[tuple[str, int], str] = {}
    for method_name, method_candidates in candidates.items():
        method_candidates = sorted(method_candidates)
        for target_len in DAMAGE_LENGTHS:
            usable = [item for item in method_candidates if item[0] >= target_len]
            if usable:
                selected[(method_name, target_len)] = usable[0][1]
    return selected


def evaluate_damaged_one(
    input_raw: str,
    params_raw: str | None,
    target_len: int,
    ratios: tuple[float, ...],
) -> tuple[str, dict[str, float]]:
    input_path = Path(input_raw).expanduser().resolve()
    params_path = Path(params_raw).expanduser().resolve() if params_raw else None
    jsonl_path, params_path = resolve_artifacts(input_path, params_path)
    file_params = load_json(params_path) if params_path else None
    rows = list(iter_jsonl(jsonl_path))
    if not rows:
        raise ValueError(f"no rows in {jsonl_path}")

    first_params = file_params or rows[0].get("params")
    if not isinstance(first_params, dict):
        raise ValueError(f"{input_path}: damaged evaluation requires params")
    method_name = method_name_from_params(first_params)
    decoder = known_decoder(method_name)
    if decoder is None:
        raise ValueError(f"{method_name!r} has no built-in damaged-text decoder")
    params = parse_params(first_params)

    scores: dict[str, list[float]] = {
        f"rate_damage{str(ratio).replace('.', '_')}_len{target_len}": []
        for ratio in ratios
    }
    for row_index, row in enumerate(rows):
        raw_params = row.get("params")
        row_params = parse_params(raw_params) if isinstance(raw_params, dict) else params
        bits = normalize_bits(row.get("bits", first_params.get("bits") if file_params else None))
        if len(bits) != 8:
            continue
        tokens = token_ids_from_row(row, None)[:target_len]
        if len(tokens) < row_params.window_size + 1:
            continue
        for ratio in ratios:
            key = f"rate_damage{str(ratio).replace('.', '_')}_len{target_len}"
            seed = f"{input_path.name}|{row_index}|{target_len}|{ratio}"
            damaged_tokens = deterministic_token_damage(tokens, ratio, seed)
            result = decoder(damaged_tokens, bits, row_params)
            scores[key].append(float(result["bit_accuracy"]))

    return method_name, {key: 100.0 * mean(values) for key, values in scores.items() if values}


def evaluate_damaged(args: argparse.Namespace) -> dict[str, Any]:
    selected = select_damage_sources(args.input, args.params)
    ratios = tuple(float(ratio) for ratio in getattr(args, "damage_ratios", DAMAGE_RATIOS))
    results: dict[str, dict[str, float]] = {}
    for (method_name, target_len), input_raw in sorted(selected.items()):
        method_name, metrics = evaluate_damaged_one(
            input_raw,
            args.params,
            target_len,
            ratios,
        )
        results.setdefault(method_name, {}).update(metrics)
    if not results:
        return {}
    return {"damaged_8bit_extraction": {"results": results}}


def load_ppl_model(model_name: str | None):
    if model_name is None:
        return None, None
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("torch and transformers are required for --compute-ppl") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        model.to("cpu")
    model.eval()
    return tokenizer, model


_PPL_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def get_ppl_model(model_name: str | None):
    if model_name is None:
        return None, None
    if model_name not in _PPL_MODEL_CACHE:
        _PPL_MODEL_CACHE[model_name] = load_ppl_model(model_name)
    return _PPL_MODEL_CACHE[model_name]


def generation_ppl(prompt: str, generation_ids: list[int], tokenizer: Any, model: Any) -> float:
    import torch

    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids[0].tolist()
    input_ids = torch.tensor([prompt_ids + generation_ids], dtype=torch.long, device=model.device)
    labels = input_ids.clone()
    labels[:, : len(prompt_ids)] = -100
    with torch.inference_mode():
        loss = model(input_ids=input_ids, labels=labels).loss
    return float(torch.exp(loss).detach().cpu().item())


def evaluate_one(input_raw: str, params_raw: str | None, details_raw: str | None, compute_ppl: bool) -> dict[str, Any]:
    input_path = Path(input_raw).expanduser().resolve()
    params_path = Path(params_raw).expanduser().resolve() if params_raw else None
    jsonl_path, params_path = resolve_artifacts(input_path, params_path)

    file_params = load_json(params_path) if params_path else None
    rows = list(iter_jsonl(jsonl_path))
    if not rows:
        raise ValueError(f"no rows in {jsonl_path}")

    first_params = file_params or rows[0].get("params")
    if not isinstance(first_params, dict):
        raise ValueError(
            "params must be supplied via --params, generation_params.json, or row['params']"
        )
    params = parse_params(first_params)
    method_name = method_name_from_params(first_params)
    decoder = known_decoder(method_name)
    output_length = int(first_params.get("max_new_tokens", 100))
    needs_tokenizer = any("token_ids" not in row and "generation_token_ids" not in row for row in rows)
    tokenizer = load_tokenizer(params.tokenizer_name) if needs_tokenizer else None
    ppl_tokenizer, ppl_model = get_ppl_model(params.tokenizer_name) if compute_ppl else (None, None)

    details: list[dict[str, Any]] = []
    bits_len = 0
    for index, row in enumerate(rows):
        raw_params = row.get("params")
        row_params = parse_params(raw_params) if isinstance(raw_params, dict) else params
        bits = normalize_bits(row.get("bits", first_params.get("bits") if file_params else None))
        bits_len = len(bits)
        tokens = token_ids_from_row(row, tokenizer)
        if len(tokens) < row_params.window_size + 1:
            continue
        if "decoded_bits" in row or "predicted_bits" in row:
            result = score_decoded_bits(row.get("decoded_bits", row.get("predicted_bits")), bits)
        elif decoder is not None:
            result = decoder(tokens, bits, row_params)
        else:
            raise ValueError(
                f"method {method_name!r} is not a built-in detector; include decoded_bits "
                "or predicted_bits in each generation artifact row"
            )
        if ppl_model is not None:
            result["ppl"] = generation_ppl(row.get("prompt", ""), tokens, ppl_tokenizer, ppl_model)
        details.append(
            {
                "index": index,
                "prompt": row.get("prompt", ""),
                "bits": bits,
                "num_tokens": len(tokens),
                **result,
            }
        )

    return summarize(
        details,
        Path(details_raw).resolve() if details_raw else None,
        method_name,
        bits_len or len(normalize_bits(first_params.get("bits", "0"))),
        output_length,
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "damaged_only", False):
        return {"experiments": evaluate_damaged(args)}

    combined: dict[str, Any] = {"experiments": {"clean_message_extraction": {"results": {}}}}
    for idx, input_raw in enumerate(args.input):
        details = None
        if args.details:
            details_path = Path(args.details)
            details = str(details_path.with_name(f"{details_path.stem}_{idx}{details_path.suffix}"))
        one = evaluate_one(input_raw, args.params, details, args.compute_ppl)
        results = combined["experiments"]["clean_message_extraction"]["results"]
        for method_name, metrics in one.items():
            results.setdefault(method_name, {}).update(metrics)
    if not getattr(args, "skip_damaged", False):
        combined["experiments"].update(evaluate_damaged(args))
    return combined


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate BiMark JSONL artifacts")
    parser.add_argument(
        "input",
        nargs="*",
        help="Directory with generation_text.jsonl, or a generation JSONL file; defaults to outputs/* artifacts",
    )
    parser.add_argument("--params", help="Optional generation_params.json path")
    parser.add_argument(
        "--output",
        default="scoring/scores.json",
        help="Where to write scores JSON",
    )
    parser.add_argument(
        "--details",
        default="scoring/bimark_eval_details.json",
        help="Optional per-record details output; pass an empty string to disable",
    )
    parser.add_argument("--compute-ppl", action="store_true", help="Score generated-token perplexity with the artifact model")
    parser.add_argument(
        "--damaged-only",
        action="store_true",
        help="Write only the damaged-text robustness experiment",
    )
    parser.add_argument(
        "--skip-damaged",
        action="store_true",
        help="Only score clean extraction; by default 8-bit artifacts also get damaged-text robustness metrics",
    )
    parser.add_argument(
        "--damage-ratios",
        nargs="+",
        type=float,
        default=list(DAMAGE_RATIOS),
        help="Fractions of generated tokens to corrupt for damaged-text robustness scoring",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.input:
        args.input = discover_inputs()
    if not args.input:
        raise FileNotFoundError("no generation artifacts found; pass input paths or create outputs/* artifacts")
    scores = evaluate(args)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
