# llm-in-mac

**Run text, speech, and video models natively on your Mac. Pure C and Metal. No Python, PyTorch, or MLX in the inference path.**

Each model gets its own hand-written runtime: a fixed graph, memory-mapped weights, and Metal compute kernels shaped for that model on Apple Silicon. You build one binary, point it at the weights, and it runs.

| Model | What it does | Interface |
|---|---|---|
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | Chat and text generation | Terminal chat, OpenAI-compatible API |
| [MiniMax-H3](models/minimax-h3/README.md) | Text or image → video with audio | CLI, ComfyUI nodes |
| [Whisper large-v3-turbo](models/whisper-large-v3-turbo/README.md) | Speech → text with word times and speakers | OpenAI-style transcription API |
| [Qwen3-ASR-1.7B](models/qwen3-asr-1.7b/README.md) | Multilingual speech → text with speakers | OpenAI-style transcription API |
| [Speaker diarization](models/speaker-diarization-community-1/README.md) | Who spoke when | CLI, built into both speech servers |

For comparison, measured on llama.cpp rather than a native runtime: [Qwen4-35B-A3B on a Mac Studio M5 Max](models/qwen4-35b-a3b/README.md), 76 → 133 tokens/s single stream.

## Set it up with an AI assistant

Copy this prompt into Claude Code, Codex, Cursor, or any coding agent running on your Mac:

```text
Set up https://github.com/baryhuang/llm-in-mac on this Mac.

1. Check that this is an Apple Silicon Mac, and report the chip, memory, and macOS version.
2. Clone the repository and read README.md.
3. Run `make test` and confirm it passes.
4. Ask me which model I want: Qwen3.8-27B (chat), MiniMax-H3 (video),
   Whisper large-v3-turbo (transcription), Qwen3-ASR-1.7B (multilingual transcription),
   or speaker diarization. Warn me if this Mac looks short on memory for that model.
5. Follow that model's section in README.md and the guide it links to: build the runtime,
   download the pinned weights, and prepare the model images.
6. Start it, send one test request, and show me the output and the command to run it again.

Do not install Python packages for inference; the runtimes are native binaries.
Stop and ask before any download larger than 5 GB.
```

Everything below is written so that you, or an agent, can follow it top to bottom.

## Requirements

- An Apple Silicon Mac
- Xcode command line tools: `xcode-select --install`
- For Qwen3.8-27B and MiniMax-H3: full Xcode, for the offline Metal compiler (`xcrun metal`)
- For the speech models: macOS 26 or later (Metal 4). Their shaders compile at run time, so the command line tools are enough.
- The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) (`hf`) to download weights
- Python 3, only for the optional Qwen3.8 HTTP server and helper scripts

Weights are not included. Each model section says where they come from.

## Quick start

```sh
git clone https://github.com/baryhuang/llm-in-mac.git
cd llm-in-mac
make test
```

`make test` needs only a C compiler. It uses no weights and no GPU, and should end without errors.

Build everything, or one model at a time:

```sh
make all                                   # every runtime and tool
make qwen38-m3-chat qwen38-tools           # Qwen3.8-27B
make minimax-h3-m3-e2e                     # MiniMax-H3
make speech speech-tools                   # Whisper, Qwen3-ASR, diarization
```

Binaries are written to `build/`. Run all commands from the repository root.

## Chat with Qwen3.8-27B

The packed model is about 15 GB, and the runtime needs memory for context on top of that.

**1. Build**

```sh
make qwen38-m3-generate qwen38-m3-chat qwen38-tools qwen38-mtp-pack
```

**2. Download the pinned checkpoints**

```sh
hf download mlx-community/Qwen3.8-27B-4bit \
  --revision 3e6447f082e89cc7f0bc6e5441afd38dfce760ff --local-dir weights/qwen38
hf download mlx-community/Qwen3.8-27B-MTP-4bit \
  --revision b643c01b6d3b094e325edb6ebd832e16c486c575 --local-dir weights/qwen38-mtp
```

**3. Pack them into runtime images**

```sh
compiler/qwen3.8-27b/apple-m3-pro/qwen38_compile_runtime_images.sh \
  weights/qwen38/model-00001-of-00003.safetensors \
  weights/qwen38/model-00002-of-00003.safetensors \
  weights/qwen38/model-00003-of-00003.safetensors \
  weights/qwen38/tokenizer.json runtime/qwen38

MTP=76663c101e7e8ea9c0ae17bcb95183cd7f733ce424c912b8b264a7b1c48e4cc6
build/qwen38-m3-attention-pack weights/qwen38-mtp/model.safetensors runtime/qwen38/mtp-layer.q38att $MTP 64
build/qwen38-mtp-pack weights/qwen38-mtp/model.safetensors runtime/qwen38/mtp.q38mtp $MTP
```

The packers verify every source file's SHA-256 and refuse a mismatch.

**4. Run**

```sh
export QWEN38_MODEL_DIR=$PWD/runtime/qwen38

tools/qwen38_chat.sh --terminal                                   # interactive chat
tools/qwen38_chat.sh 'Explain why virtual memory uses pages.'     # one prompt
python3 tools/qwen38_serve.py --model-dir "$QWEN38_MODEL_DIR"     # API on http://127.0.0.1:8199/v1
```

**5. Call the API**

```sh
curl -s http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}]}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8199/v1`. To drive a coding agent with the local model, use [`tools/codex-qwen`](tools/codex-qwen) or [`tools/opencode-qwen`](tools/opencode-qwen).

Full guide, image format, and measurements: [Qwen3.8-27B on Apple M3 Pro](models/qwen3.8-27b/targets/apple-m3-pro/README.md).

## Generate video with MiniMax-H3

The weights take about 46 GB on disk, including a 28 GB text encoder.

**1. Build**

```sh
make minimax-h3-m3-e2e minimax-h3-tools
```

**2. Prepare the weights**

Follow the [MiniMax-H3 target guide](models/minimax-h3/targets/apple-m3-pro/README.md#run-a-prompt). Pinned repositories, file sizes, and checksums are in [`models/minimax-h3/source.json`](models/minimax-h3/source.json).

**3. Generate**

```sh
MINIMAX_H3_TEXT_ENCODER=/absolute/path/to/text_encoder.safetensors \
  tools/minimax_h3_generate.sh "a jeweled hummingbird hovering beside a red flower"
```

The default is a quick 128×128, 22-frame clip at 24 fps. Change it with environment variables:

| Variable | Meaning |
|---|---|
| `MINIMAX_H3_WIDTH`, `MINIMAX_H3_HEIGHT` | Output size, for example `864` and `480` |
| `MINIMAX_H3_FRAMES` | Frame count; must be `17n + 5`, for example `22` or `124` |
| `MINIMAX_H3_SEED` | Random seed |
| `MINIMAX_H3_FIRST_IMAGE`, `MINIMAX_H3_LAST_IMAGE` | Optional conditioning images |
| `MINIMAX_H3_OUTPUT_DIR` | Where the MP4 and metrics are written |

Generation is fully offline: the command exits rather than download anything. For a graphical workflow, install the [ComfyUI nodes](tools/comfyui/minimax_h3_native/README.md).

## Label speakers (diarization)

Finds who spoke when in a recording. It is a C and Metal port of the `pyannote/speaker-diarization-community-1` pipeline: segmentation, speaker embeddings, and clustering. Use it on its own, or let the speech servers below call it to attach a speaker to every segment.

**1. Build**

```sh
make speech speech-tools
```

**2. Download the speaker model**

Accept the access conditions for [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1), then:

```sh
hf download pyannote/speaker-diarization-community-1 \
  --revision 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee --local-dir weights/community1-src \
  --include 'segmentation/pytorch_model.bin' 'embedding/pytorch_model.bin' 'plda/*.npz'

mkdir -p weights/community1
cp weights/community1-src/segmentation/pytorch_model.bin weights/community1/segmentation-pytorch_model.bin
cp weights/community1-src/embedding/pytorch_model.bin    weights/community1/embedding-pytorch_model.bin
cp weights/community1-src/plda/xvec_transform.npz        weights/community1/plda-xvec_transform.npz
cp weights/community1-src/plda/plda.npz                  weights/community1/plda-plda.npz
```

The checkpoints are read as published; there is no conversion step.

**3. Run**

```sh
build/diarize-community-metal weights/community1 clip.wav
```

Input is a mono PCM16 16 kHz WAV of up to five minutes. The command prints the speaker intervals as JSON. A five-minute clip takes about 4 seconds on a Mac mini M6 and about 2.5 seconds on a Mac Studio M5 Max.

Full guide, checksums, and licenses: [Speaker diarization (Community-1)](models/speaker-diarization-community-1/README.md).

## Transcribe speech

Both speech servers expose the same API. Whisper returns word-level timestamps; Qwen3-ASR is the multilingual option. Run one at a time on a given port.

**1. Build**

```sh
make speech speech-tools
```

**2. Point the server at the speaker model**

Follow [Label speakers](#label-speakers-diarization) to download it, then:

```sh
export WHISPER_DIARIZATION_MODELS=$PWD/weights/community1
```

Whisper needs this only for speaker labels. Qwen3-ASR always needs it, because it transcribes one speaker turn at a time.

**3a. Run Whisper large-v3-turbo**

```sh
hf download ggerganov/whisper.cpp ggml-large-v3-turbo.bin --local-dir weights/whisper
build/whisper-turbo-import-ggml weights/whisper/ggml-large-v3-turbo.bin weights/whisper/turbo-q8.whtrbo

build/whisper-turbo-server-metal weights/whisper/turbo-q8.whtrbo 8091
```

**3b. Or run Qwen3-ASR-1.7B**

```sh
hf download mlx-community/Qwen3-ASR-1.7B-8bit --local-dir weights/qwen3-asr

build/qwen3-asr-server-metal weights/qwen3-asr 8091
```

**4. Send audio**

Input is a mono 16 kHz WAV of up to five minutes. Convert anything else first:

```sh
ffmpeg -i input.m4a -ac 1 -ar 16000 clip.wav
```

```sh
# Words with speakers
curl -s http://127.0.0.1:8091/v1/audio/transcriptions \
  -F file=@clip.wav -F model=gpt-4o-transcribe-diarize -F response_format=diarized_json

# Whisper, words only
curl -s http://127.0.0.1:8091/v1/audio/transcriptions \
  -F file=@clip.wav -F model=whisper-1 -F response_format=json

# Health check
curl -s http://127.0.0.1:8091/health
```

**Without a server**

```sh
build/qwen3-asr-server-metal weights/qwen3-asr --wav clip.wav        # transcript as JSON
```

**Speed on three Macs** (Qwen3-ASR with speaker labels, five-minute clips, 2026-12-04 and 12-05)

| | Mac Studio M5 Max | Mac mini M6 | Mac Studio M1 Max |
|---|---|---|---|
| GPU cores, memory | 32, 36 GB | 12, 16 GB | 24, 32 GB |
| One clip | 4.1 s | 9.7 s | 11.4 s |
| Clips per hour, best | 1,206 (3 servers) | 403 (2 servers) | 370 (2 servers) |

Each machine produces the same transcripts. Method and per-machine settings: [Qwen3-ASR](models/qwen3-asr-1.7b/README.md#measured-on-three-macs).

Guides: [Whisper](models/whisper-large-v3-turbo/README.md) · [Qwen3-ASR](models/qwen3-asr-1.7b/README.md)

## Command reference

| Command | Purpose |
|---|---|
| `make test` | Run the weight-free C tests |
| `make all` | Build every runtime and tool |
| `make clean` | Remove build outputs |
| `tools/qwen38_chat.sh` | Qwen3.8 one-shot prompt, terminal chat, or Chatbox setup |
| `tools/qwen38_serve.py` | Qwen3.8 OpenAI-compatible HTTP API |
| `tools/qwen38_monitor.py` | Record CPU, GPU, and memory use |
| `tools/codex-qwen`, `tools/opencode-qwen` | Run coding agents on the local model |
| `tools/minimax_h3_generate.sh` | Generate a video with audio from a prompt |
| `tools/compare/run_all_sets.sh` | Compare Qwen3.8 against mlx-lm, oMLX, and llama.cpp |
| `build/whisper-turbo-server-metal` | Whisper transcription server |
| `build/qwen3-asr-server-metal` | Qwen3-ASR transcription server |
| `build/diarize-community-metal` | Standalone speaker diarization |

More options: [`tools/README.md`](tools/README.md).

## How it works

| Principle | In practice |
|---|---|
| One runtime per model | Layer counts, tensor shapes, and buffer lifetimes are compile-time constants. There is no general graph executor. |
| Weights prepared offline | Packers verify source checksums and write immutable images that the runtime memory-maps. Qwen3-ASR and the diarization read published checkpoints directly. |
| Metal kernels written for the model | Shaders target the exact matrix shapes and quantization layouts in use. The speech runtimes run matrix products through Metal 4 tensor operations. |
| State owned by the runtime | KV caches and recurrent state live inside the engine, which lets Qwen3.8 checkpoint and restore long prompt prefixes between requests. |
| Thin front ends | Shell and Python handle terminals and HTTP for Qwen3.8; the speech servers are single C binaries. All inference is native. |

Design details: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Repository layout

```text
models/<model>/                    documentation, source pins, results
models/<model>/targets/apple-*/    Metal shaders and Objective-C backends for one Mac
models/<model>/targets/generic/    portable C the Metal runtime builds on
compiler/                          offline weight readers and packers
tools/                             launchers, servers, monitoring, comparisons
tests/                             C regression tests
Makefile                           all builds; outputs go to build/
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `xcrun: error: unable to find utility "metal"` | Install full Xcode and run `sudo xcode-select -s /Applications/Xcode.app`. Only Qwen3.8 and MiniMax-H3 need it. |
| A packer reports a hash mismatch | The download is incomplete or a different revision. Download again with the pinned `--revision`. |
| A speech server fails to compile its shaders | Metal 4 needs macOS 26 or later. |
| `WHISPER_DIARIZATION_MODELS is not set` | Export it to the directory from the speaker-model step. |
| The transcription API rejects the file | Convert to mono 16 kHz WAV and keep it under five minutes. |
| The Mac swaps heavily or the process is killed | The model needs more memory than is free. Close other apps, or use a Mac with more memory. |

## License

[MIT](LICENSE). Copyright (c) 2026 Bury Huang.

The diarization port includes Apache-2.0 code; see its [third-party notice](models/speaker-diarization-community-1/THIRD_PARTY.md). Model weights carry their own licenses from their publishers.
