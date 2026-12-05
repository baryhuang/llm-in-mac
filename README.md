# llm-in-mac

Native inference runtimes for large generative models on Apple Silicon, written in C and Objective-C directly against the Metal API.

Each runtime is built for one model on one machine. The model graph is fixed at compile time, weights are packed offline into memory-mapped images, and every hot path is a Metal compute kernel specialized for that model's tensor shapes and quantization layout. Inference runs in a single native process with no Python, PyTorch, MLX, GGML, or other general-purpose framework in the loop.

## Models

| Model | Task | Capabilities |
|---|---|---|
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | Text generation | Resident chat, batched prompt prefill, sampling, adaptive multi-token prediction (MTP), prefix state reuse, and an OpenAI-compatible local HTTP API |
| [MiniMax-H3](models/minimax-h3/README.md) | Video and audio generation | Text- and image-conditioned video with synchronized stereo audio: tokenizer, text conditioner, H3 transformer, video and audio VAEs, and MP4 output |

Both runtimes are developed and measured on a MacBook Pro with an Apple M3 Pro (11-core CPU, 14-core GPU) and 36 GB of unified memory. Build procedures, pinned checkpoints, measurements, and correctness checks are documented per target:

- [Qwen3.8-27B on Apple M3 Pro](models/qwen3.8-27b/targets/apple-m3-pro/README.md)
- [MiniMax-H3 on Apple M3 Pro](models/minimax-h3/targets/apple-m3-pro/README.md)

Recorded results apply to the stated model, quantization, hardware, and inputs.

## Design

| Principle | Implementation |
|---|---|
| Fixed graph | Each runtime executes one known architecture. Layer counts, tensor shapes, and buffer lifetimes are compile-time constants. |
| Offline packing | Packers verify the SHA-256 of every source checkpoint and emit immutable images with a format magic, version, source hash, and tensor metadata. The runtime maps these images and rejects any mismatch. |
| Specialized Metal kernels | Shaders are written for the exact matrix shapes, affine Q4/Q8 layouts, and sequence-length buckets the model uses. |
| Owned state | The runtime owns KV caches and recurrent state directly, which enables checkpointing and restoring conversation prefixes inside the engine. |
| Thin front ends | Shell and Python tools handle terminals, HTTP, and UI integration; all inference stays in the C/Metal process. |

[`ARCHITECTURE.md`](ARCHITECTURE.md) describes the compiler and runtime contracts in detail.

## Repository layout

| Path | Contents |
|---|---|
| [`models/`](models/) | Per-model documentation, source pins, C/Objective-C runtime code, Metal shaders, benchmarks, and results |
| [`compiler/`](compiler/) | Offline checkpoint readers and weight-image packers |
| [`tools/`](tools/) | Chat and HTTP launchers, video generation, monitoring, and comparison scripts |
| [`tests/`](tests/) | C regression tests |
| [`Makefile`](Makefile) | Builds runtimes, packers, benchmarks, and tests into `build/` |

Within `models/<model>/`, `targets/apple-m3-pro/` holds the Metal shaders, Objective-C backends, and measured results. `targets/generic/` holds portable C planning code that the Metal runtime builds on. Command front ends, benchmarks, and numerical checks live in `commands/`, `benchmarks/`, and `validation/`.

## Requirements

- macOS on Apple Silicon
- Xcode with the Metal compiler (`xcrun metal`)
- A C11 and Objective-C compiler, and Make
- Python 3 for the HTTP server and helper scripts
- Model checkpoints, downloaded separately at the revisions pinned in each model's documentation

Weights, packed images, and build outputs are not stored in the repository.

## Build

Run all commands from the repository root.

```sh
make all
```

This builds both runtimes, their Metal libraries, and the weight packers. Individual targets, such as `make qwen38-m3-chat` or `make minimax-h3-m3-e2e`, build one component.

## Test

```sh
make test
```

The test suite checks safetensors parsing, hashing, sampling, and the MiniMax-H3 planning code. It requires only a C compiler and Make; it uses no model weights and no GPU. Tests that execute the full model on Metal are described in [`tests/README.md`](tests/README.md).

## Run Qwen3.8-27B

Build the runtime and packers:

```sh
make qwen38-m3-generate qwen38-m3-chat qwen38-tools qwen38-mtp-pack
```

Pack the pinned checkpoint into runtime images by following the [compilation guide](models/qwen3.8-27b/targets/apple-m3-pro/README.md#compile-the-model-images), then start a terminal chat:

```sh
QWEN38_MODEL_DIR=/path/to/qwen38-runtime tools/qwen38_chat.sh --terminal
```

Serve the OpenAI-compatible API:

```sh
python3 tools/qwen38_serve.py --model-dir /path/to/qwen38-runtime
# API base URL: http://127.0.0.1:8199/v1
```

The server forwards requests to one resident C/Metal process. [`tools/codex-qwen`](tools/codex-qwen) and [`tools/opencode-qwen`](tools/opencode-qwen) run the Codex CLI and opencode against it.

## Run MiniMax-H3

Build the runtime:

```sh
make minimax-h3-m3-e2e
```

Prepare the weights as described in the [target guide](models/minimax-h3/targets/apple-m3-pro/README.md), then generate a clip from a prompt:

```sh
MINIMAX_H3_TEXT_ENCODER=/path/to/text_encoder.safetensors \
  tools/minimax_h3_generate.sh "a jeweled hummingbird hovering beside a red flower"
```

The default output is 128×128 at 24 fps with 22 frames. `MINIMAX_H3_WIDTH`, `MINIMAX_H3_HEIGHT`, `MINIMAX_H3_FRAMES`, and `MINIMAX_H3_SEED` override the geometry and seed. Generation is fully offline and exits if any required weight file is missing.

## Tools

| Entry point | Purpose |
|---|---|
| [`tools/qwen38_chat.sh`](tools/qwen38_chat.sh) | One-shot prompts, resident terminal chat, and Chatbox setup |
| [`tools/qwen38_serve.py`](tools/qwen38_serve.py) | OpenAI-compatible HTTP API over the resident runtime |
| [`tools/qwen38_monitor.py`](tools/qwen38_monitor.py) | Record CPU, GPU, and memory usage on Apple Silicon |
| [`tools/codex-qwen`](tools/codex-qwen) · [`tools/opencode-qwen`](tools/opencode-qwen) | Run coding agents against the local model |
| [`tools/minimax_h3_generate.sh`](tools/minimax_h3_generate.sh) | Generate video and audio from a prompt |
| [MiniMax-H3 ComfyUI nodes](tools/comfyui/minimax_h3_native/README.md) | Text and image input, queueing, and output display for the native runtime |
| [`tools/compare/`](tools/compare/) | Run fixed Qwen3.8 workloads through mlx-lm, oMLX, and llama.cpp for comparison |

See [`tools/README.md`](tools/README.md) for options and configuration.

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Bury Huang.
