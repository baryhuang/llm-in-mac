# Qwen4-35B-A3B on llama.cpp (measurements)

Single-stream generation speed of Qwen4-35B-A3B on a Mac Studio M5 Max with llama.cpp, step by step, measured 2026-12-05. This is not a native runtime in this repository: the model ran on llama.cpp's Metal backend. The changes are recorded here next to the native runtimes for comparison.

## Setup

| Property | Value |
|---|---|
| Machine | Mac Studio, Apple M5 Max (18-core CPU, 32-core GPU, 36 GB) |
| Model | Qwen4-35B-A3B, mixture of experts with about 3B active parameters per token |
| Baseline weights | Original Q4_K_M GGUF |
| Baseline runtime | llama.cpp 1.1.1 (Homebrew build), default settings |
| Speed: synthetic | `llama-bench` token generation, which cannot use speculative decoding |
| Speed: real | Tokens per second over HumanEval generations, single stream |
| Quality | HumanEval pass count (164 problems) and perplexity |

## What moved single-stream speed

Each row adds one change to the row above.

| Step | What it is | `llama-bench` tok/s | HumanEval tok/s | HumanEval pass | Perplexity |
|---|---|---|---|---|---|
| Baseline | llama.cpp 1.1.1, original Q4_K_M, defaults | 76.2 | 76.4 | 153/164 | 7.566 |
| Speculative decoding (2 drafts), flash attention off, prompt cache off | llama.cpp settings | 79.6 | 120.6 | 153/164 | 7.566 |
| v2 weights (dense tensors requantized to 4 bits) | New weight file | 91.4 | 128.8 | 155/164 | 7.689 |
| llama.cpp built from source | Build | 95.8 | not run | not run | same file |
| Fused tail kernels + 8-bit kernel changes | Patch to llama.cpp's Metal backend | 99.2 | 133.0 | 155/164 | same file |

The `llama-bench` column isolates the weights and the kernels. The HumanEval column is the single-stream speed with every setting in effect.

End to end: **76.4 → 133.0 tok/s (+74 %)** on HumanEval. The pass count went from 153/164 to 155/164 (94.5 %).

## Each change, ranked by gain

1. **Speculative decoding: +58 %** (HumanEval 76.4 → 120.6 tok/s, same 153/164). Each step verifies 3 rows and accepts 2.65 tokens on average. One step takes about 20.6 ms and yields what plain decoding needs about 27 ms for. This is a setting, not new code. Flash attention and the prompt cache were turned off in the same step, so the 58 % belongs to the three settings together.
2. **v2 weight repack: +15 % plain, +7 % with speculation** (`llama-bench` 79.6 → 91.4; HumanEval 120.6 → 128.8). The dense tensors were requantized to 4 bits. Perplexity rose from 7.566 to 7.689, inside its ±0.13 error bar, and HumanEval came out at 155/164. A v3 that moved more tensors to 4 bits was 5 % faster again but dropped HumanEval to 145/164, so v2 was kept.
3. **Source build: +5 %** (`llama-bench` 91.4 → 95.8). Measured, but why the local build beats the Homebrew build has not been explained.
4. **Fused kernels: +3.5 % plain, +3.3 % with speculation** (`llama-bench` 95.8 → 99.2; HumanEval 128.8 → 133.0). This is the only step that is new kernel code:

   | Kernel change | Gain |
   |---|---|
   | Hyper-connection tail kernel (fused) | +2.5 % |
   | 8-bit kernel | +1 % |
   | Feed-forward fusion | +0.3 % |

   A 300-token greedy generation is identical to the unpatched build.

HumanEval was not run between the source build and the kernel patch, so the HumanEval gain from 128.8 to 133.0 cannot be attributed to the kernels alone; the `llama-bench` comparison (95.8 → 99.2) is the kernels' share.

## Why the kernel work gained least

The large matrix products already run at the GPU's memory streaming rate. Kernel changes can only recover the small fixed costs between them. The large gains came from doing fewer sequential decode steps (speculative decoding) and reading fewer bytes per token (4-bit dense tensors).

## Not in this repository

The v2 weight file, the llama.cpp Metal patch and the benchmark scripts stayed on the Mac Studio where the runs were made. The tables above are the recorded results.
