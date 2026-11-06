# BiMark: Unbiased Multilayer Watermarking for Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.21602"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.21602-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.21602](https://arxiv.org/abs/2506.21602) |
|:---|:---|
| **Domain** | LLM watermarking / AI-generated text provenance |
| **TL;DR** | BiMark embeds extractable multi-bit messages into LLM-generated text while preserving text quality and allowing detection without access to the generating model. |

## Summary

The paper studies inference-time watermarking for LLM text where a watermark should carry useful provenance bits, remain recoverable from short outputs, and avoid degrading generated text. Existing multi-bit methods can recover messages but often trade away quality, while many quality-preserving methods do not support message extraction. BiMark combines unbiased reweighting, multiple independent watermarking layers, and message encoding so that message bits can be extracted from generated text using only the text and secret key material. The main evidence comes from extraction-rate and perplexity comparisons against MPAC, robustness to synonym substitution, and downstream summarization and translation quality.

## Problem

Can generated LLM text carry a recoverable multi-bit provenance message while preserving the utility and fluency of the generated text, and can that message be extracted without access to the generating model?

## The paper's method

BiMark is an inference-time multi-bit LLM watermarking framework designed to jointly support text quality preservation, model-agnostic detection, and message extraction.

## Key results of the paper

- On clean C4-RealNewslike generations, BiMark reports higher message extraction rates than MPAC for 8-, 16-, and 32-bit messages while also reporting lower perplexity.
- Under synonym substitution damage, BiMark reports higher 8-bit extraction rates than MPAC across damage ratios from 0.1 to 0.3 and lengths from 25 to 300 tokens.
- On summarization and machine translation, BiMark reports downstream task scores comparable to no-watermark and other quality-preserving watermark baselines.

## Run it

```bash
pip install sciworld
sw research 2506.21602 --mode innovate --agent claude-code
sw evaluate 2506.21602
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

