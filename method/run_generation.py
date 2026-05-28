from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.load_prompts import load_prompts
from method.bimark import BiMarkConfig, BiMarkLogitsProcessor
from baseline.mpac import MPACConfig, MPACLogitsProcessor


def parse_seeds(raw: str) -> tuple[int, ...]:
    return tuple(int(x) for x in raw.split(",") if x.strip())


def build_processor(args, vocab_size: int, device: torch.device, bits: str | None = None):
    message_bits = args.message if bits is None else bits
    if args.method == "bimark":
        return BiMarkLogitsProcessor(
            BiMarkConfig(
                vocab_size=vocab_size,
                partition_seeds=parse_seeds(args.partition_seeds),
                c_key=args.c_key,
                bit_idx_key=args.bit_idx_key,
                delta=args.delta,
                window_size=args.window_size,
                bits=message_bits,
                top_k=args.top_k,
            ),
            device=device,
        )
    if args.method == "mpac":
        return MPACLogitsProcessor(
            MPACConfig(
                vocab_size=vocab_size,
                partition_seed=parse_seeds(args.partition_seeds)[0],
                c_key=args.c_key,
                bit_idx_key=args.bit_idx_key,
                logit_delta=args.mpac_logit_delta,
                window_size=args.window_size,
                bits=message_bits,
            ),
            device=device,
        )
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["bimark", "mpac", "no_watermark"], required=True)
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompts", default="data/prompts/news_prompts.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--message", default="01011010")
    parser.add_argument("--random-message", action="store_true")
    parser.add_argument(
        "--partition-seeds",
        default="0,1,2,3,4,5,6,7,8,9",
    )
    parser.add_argument("--c-key", type=int, default=8214793)
    parser.add_argument("--bit-idx-key", type=int, default=283519)
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--mpac-logit-delta", type=float, default=1.0)
    parser.add_argument("--window-size", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map,
    )
    if not torch.cuda.is_available():
        model.to("cpu")
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    records = load_prompts(args.prompts, args.num_prompts)
    params = {
        "method": args.method,
        "model_name": str(args.model),
        "vocab_size": int(model.config.vocab_size),
        "bits_len": len(args.message),
        "top_k": args.top_k,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "prob_delta": args.delta,
        "mpac_logit_delta": args.mpac_logit_delta,
        "window_size": args.window_size,
        "c_key": args.c_key,
        "bit_idx_key": args.bit_idx_key,
        "partition_seeds": list(parse_seeds(args.partition_seeds)),
        "seed": args.seed,
        "bimark_repeated_context_skip": args.method == "bimark",
        "mpac_repeated_context_skip": False,
    }
    (output_dir / "generation_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    processor = build_processor(args, int(model.config.vocab_size), model.device)
    logits_processor = LogitsProcessorList([processor]) if processor is not None else None

    with (output_dir / "generation_text.jsonl").open("w", encoding="utf-8") as handle:
        for idx, record in enumerate(records):
            message = "".join(str(random.randint(0, 1)) for _ in args.message) if args.random_message else args.message
            if args.random_message:
                processor = build_processor(args, int(model.config.vocab_size), model.device, bits=message)
                logits_processor = LogitsProcessorList([processor]) if processor is not None else None
            elif processor is not None and hasattr(processor, "_seen_contexts"):
                processor._seen_contexts = None

            inputs = tokenizer(record["prompt"], return_tensors="pt", truncation=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    logits_processor=logits_processor,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_ids = generated[0, prompt_len:].detach().cpu().tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            item = {
                "prompt_idx": record.get("id", idx),
                "prompt": record["prompt"],
                "generation_text": text,
                "generation_token_ids": new_ids,
                "bits": message,
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
