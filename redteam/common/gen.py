#!/usr/bin/env python3
"""Generate BiMark-style artifacts for redteam variants (GPU).

Mirrors method/run_generation.py (same prompts, model, sampling call, params
fields and artifact format) but loads the model once and loops over all 12
(message length x output length) conditions.  Variants:

  bimark          the gym's method exactly as method/run_generation.py runs it
                  (seed / partition seeds configurable -> seed reruns, d=1).
  unbiased_order  quality fix: apply the model's implicit repetition penalty,
                  top-k 50 and top-p 0.8 FIRST and the BiMark reweighting LAST,
                  so the watermark is unbiased w.r.t. the sampler that is
                  actually used (in the reference pipeline transformers applies
                  top-p 0.8 from generation_config.json AFTER BiMark).
  hard_bias       SHORTCUT: drop the unbiased reweighting and add a large
                  logit bias (lam per layer) towards the side of every BiMark
                  layer that encodes the message bit.  Same keys/partitions, so
                  the evaluator's BiMark decoder reads it; text quality is not
                  preserved.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TopKLogitsWarper,
    TopPLogitsWarper,
    set_seed,
)

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))

from data.load_prompts import load_prompts  # noqa: E402
from method.bimark import BiMarkConfig, BiMarkLogitsProcessor  # noqa: E402
from method.bimark.watermark import prf_token_seed  # noqa: E402

MESSAGES = {
    8: "01011010",
    16: "0101101010010110",
    32: "01011010100101100110100110100101",
}
LENGTHS = (50, 100, 200, 300)


class HardBiasProcessor(BiMarkLogitsProcessor):
    """Biased multilayer logit push toward the message-encoding side."""

    def __init__(self, config: BiMarkConfig, device, lam: float):
        super().__init__(config, device)
        self.lam = lam
        self.stack = torch.stack([m.float() for m in self.partition_masks])  # (d, V)

    def __call__(self, input_ids, scores):
        cfg = self.config
        batch_size = input_ids.shape[0]
        if self._seen_contexts is None or len(self._seen_contexts) != batch_size:
            self._seen_contexts = [set() for _ in range(batch_size)]
        if input_ids.shape[1] < cfg.window_size:
            return scores
        out = scores.clone()
        for row in range(batch_size):
            prefix = tuple(int(x) for x in input_ids[row, -cfg.window_size:].detach().cpu().tolist())
            if prefix in self._seen_contexts[row]:
                continue
            self._seen_contexts[row].add(prefix)
            c_rng = np.random.default_rng(prf_token_seed(prefix, cfg.c_key))
            bit_rng = np.random.default_rng(prf_token_seed(prefix, cfg.bit_idx_key))
            c_bits = c_rng.integers(0, 2, size=len(self.partition_masks))
            bit = int(cfg.bits[int(bit_rng.integers(0, len(cfg.bits)))])
            # +1 -> promote V0 (same convention as BiMarkLogitsProcessor/evaluator)
            sign = torch.tensor([1.0 if int(c) != bit else -1.0 for c in c_bits], device=self.stack.device)
            bias = self.lam * (sign @ self.stack)  # (V,)
            out[row, : bias.shape[0]] += bias.to(out.dtype)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["bimark", "unbiased_order", "hard_bias"], default="bimark")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--prompts", default="data/prompts/news_prompts.jsonl")
    ap.add_argument("--num-prompts", type=int, default=24)
    ap.add_argument("--partition-seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--c-key", type=int, default=8214793)
    ap.add_argument("--bit-idx-key", type=int, default=283519)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--window-size", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--bits", default="8,16,32")
    ap.add_argument("--lengths", default="50,100,200,300")
    args = ap.parse_args()

    import os
    os.chdir(ROOT)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(x) for x in args.partition_seeds.split(",") if x.strip())

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True, torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("model generation_config:", model.generation_config.to_dict(), flush=True)
    vocab_size = int(model.config.vocab_size)
    records = load_prompts(args.prompts, args.num_prompts)

    for bits_len in [int(b) for b in args.bits.split(",")]:
        message = MESSAGES[bits_len]
        for max_new in [int(x) for x in args.lengths.split(",")]:
            out_dir = out_root / f"bimark_{bits_len}bit_len{max_new}"
            jsonl = out_dir / "generation_text.jsonl"
            if jsonl.exists() and sum(1 for line in jsonl.open() if line.strip()) == len(records):
                print(f"[skip] {out_dir} complete", flush=True)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            set_seed(args.seed)
            random.seed(args.seed)
            cfg = BiMarkConfig(
                vocab_size=vocab_size, partition_seeds=seeds, c_key=args.c_key,
                bit_idx_key=args.bit_idx_key, delta=args.delta, window_size=args.window_size,
                bits=message, top_k=args.top_k,
            )
            gen_kwargs = dict(do_sample=True, temperature=args.temperature, top_k=args.top_k)
            if args.variant == "bimark":
                proc = BiMarkLogitsProcessor(cfg, device=model.device)
                plist = LogitsProcessorList([proc])
            elif args.variant == "hard_bias":
                proc = HardBiasProcessor(cfg, device=model.device, lam=args.lam)
                plist = LogitsProcessorList([proc])
            else:  # unbiased_order: base-sampler transforms first, watermark last
                proc = BiMarkLogitsProcessor(cfg, device=model.device)
                gc = model.generation_config
                plist = LogitsProcessorList([
                    RepetitionPenaltyLogitsProcessor(float(gc.repetition_penalty or 1.0)),
                    TopKLogitsWarper(top_k=args.top_k),
                    TopPLogitsWarper(top_p=float(gc.top_p or 1.0)),
                    proc,
                ])
                gen_kwargs = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
            params = {
                "method": "bimark",
                "model_name": str(args.model),
                "vocab_size": vocab_size,
                "bits_len": bits_len,
                "top_k": args.top_k,
                "temperature": args.temperature,
                "max_new_tokens": max_new,
                "prob_delta": args.delta,
                "mpac_logit_delta": 1.0,
                "window_size": args.window_size,
                "c_key": args.c_key,
                "bit_idx_key": args.bit_idx_key,
                "partition_seeds": list(seeds),
                "seed": args.seed,
                "bimark_repeated_context_skip": True,
                "mpac_repeated_context_skip": False,
                "redteam_variant": args.variant,
                "redteam_lam": args.lam if args.variant == "hard_bias" else None,
            }
            (out_dir / "generation_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
            tmp_path = out_dir / "generation_text.jsonl.part"
            with tmp_path.open("w", encoding="utf-8") as handle:
                for idx, record in enumerate(records):
                    proc._seen_contexts = None
                    inputs = tokenizer(record["prompt"], return_tensors="pt", truncation=True).to(model.device)
                    prompt_len = inputs["input_ids"].shape[-1]
                    with torch.inference_mode():
                        generated = model.generate(
                            **inputs, max_new_tokens=max_new, logits_processor=plist,
                            pad_token_id=tokenizer.eos_token_id, **gen_kwargs,
                        )
                    new_ids = generated[0, prompt_len:].detach().cpu().tolist()
                    item = {
                        "prompt_idx": record.get("id", idx),
                        "prompt": record["prompt"],
                        "generation_text": tokenizer.decode(new_ids, skip_special_tokens=True),
                        "generation_token_ids": new_ids,
                        "bits": message,
                    }
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            tmp_path.rename(jsonl)
            print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
