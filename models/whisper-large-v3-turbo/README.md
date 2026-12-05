# Whisper large-v3-turbo

Speech-to-text with word timestamps and speaker labels, on the GPU of an Apple Silicon Mac. The encoder, decoder and the [Community-1 diarization](../speaker-diarization-community-1/README.md) networks run in Metal 4; the HTTP API, beam search, word alignment and clustering are C. No Python.

## Target

| Property | Value |
|---|---|
| Machine | Mac mini, Apple M6, 16 GB unified memory |
| Operating system | macOS 26 or later (Metal 4) |
| Weights | Whisper large-v3-turbo, INT8 weights in a `WHTRBO01` image |
| Toolchain | Xcode command line tools; the shaders are compiled at run time |

## Implementation

| Part | How |
|---|---|
| Every matrix product: encoder, cross-attention keys/values, convolution stems via im2col, attention, and the diarization ResNet34 and LSTM input projections | Metal 4 tensor op `matmul2d` (MetalPerformancePrimitives) on the GPU's neural accelerators; FP16 weights, FP32 accumulation |
| Decoder steps | One command buffer per token: GEMV, one-query attention with the alignment heads, masked argmax |
| LayerNorm, GELU, softmax, SincNet, BiLSTM recurrence, batch norm | Plain Metal compute kernels |
| HTTP API, beam search and fallbacks, word alignment, log-Mel front end, model image, clustering | Portable C in [`targets/generic/`](targets/generic/) |

All buffers are shared in unified memory, so the beam search copies the decoder cache with `memcpy`. Diarization weights are cached by tensor name. Metal specifics handled in the kernels: there is no `erf`, so GELU uses the Abramowitz-Stegun 7.1.26 approximation (error below 1.5e-7); `tanh` returns NaN for large inputs, so the LSTM clamps it.

| Path | Contents |
|---|---|
| [`targets/apple-m6/whisper_turbo_metal.m`](targets/apple-m6/whisper_turbo_metal.m) | Metal backend for the Whisper encoder and decoder and the diarization networks |
| [`targets/apple-m6/whisper_turbo_kernels.metal`](targets/apple-m6/whisper_turbo_kernels.metal) | Compute kernels |
| [`targets/generic/`](targets/generic/) | Model image, log-Mel front end and shared encoder helpers |
| [`targets/generic/server/`](targets/generic/server/) | HTTP server, request parsing, search, alignment and responses |

## Build

```sh
make speech speech-tools
```

This produces `build/whisper-turbo-server-metal` and `build/whisper-turbo-import-ggml`.

## Prepare the model

Convert the published GGML model to the runtime image:

```sh
build/whisper-turbo-import-ggml ggml-large-v3-turbo.bin turbo-q8.whtrbo
```

The importer checks that the runtime accepts the image it wrote. Speaker labels additionally need the Community-1 checkpoints described in the [diarization guide](../speaker-diarization-community-1/README.md#prepare-the-checkpoints).

## Run

```sh
WHISPER_DIARIZATION_MODELS=/path/to/community1 \
  build/whisper-turbo-server-metal turbo-q8.whtrbo 8091 127.0.0.1
```

| Endpoint | Behavior |
|---|---|
| `GET /health` | Liveness and model name |
| `POST /v1/audio/transcriptions` | Multipart upload of a mono 16 kHz WAV of at most 300 seconds. `model` is `whisper-1` or `whisper-large-v3-turbo` for words only (`response_format` `json` or `text`), or `gpt-4o-transcribe-diarize` for words with speakers (`diarized_json`). |

| Variable | Purpose |
|---|---|
| `WHISPER_DIARIZATION_MODELS` | Directory holding the Community-1 checkpoints |
| `WHISPER_API_KEY` | Require this bearer token on requests |
| `WHISPER_REQUEST_TIMEOUT` | Per-request limit in seconds, 1 to 3600 |
| `WHISPER_DIAGNOSTICS` | Log decoder and timing diagnostics |

The server holds one resident model and runs one transcription at a time.

## Measured

Mac mini M6, 16 GB, one 5-minute two-speaker clip, 2026-12-01.

| Metric | Result |
|---|---:|
| Words and speakers, end to end | about 20 s |
| Words only | 7.7 s |
| Same words as the CPU reference build | 93.9 % |
| Speaker agreement with the CPU reference build | 99.0 % |

Running two server instances adds about 11 % throughput (two concurrent clips in 33.7 s): one instance already keeps the GPU busy.

## Attribution

Alignment and decoding follow OpenAI Whisper and whisper.cpp; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
