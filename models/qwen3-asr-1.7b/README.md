# Qwen3-ASR-1.7B

Multilingual speech-to-text with speaker labels, on the GPU of an Apple Silicon Mac. The audio tower and the Qwen3 decoder run in Objective-C and Metal 4; speaker turns come from the [Community-1 diarization](../speaker-diarization-community-1/README.md). No Python.

## Target

| Property | Value |
|---|---|
| Machine | Mac mini, Apple M6, 16 GB unified memory |
| Operating system | macOS 26 or later (Metal 4) |
| Weights | `mlx-community/Qwen3-ASR-1.7B-8bit`, read as stored |
| Toolchain | Xcode command line tools; the shaders are compiled at run time |

## Model graph

| Part | Structure |
|---|---|
| Audio tower | Three 3×3 stride-2 convolutions with GELU over 128-bin log-Mel chunks of 100 frames, projection 7680 → 1024, sinusoidal positions restarting every chunk (13 tokens per second), 24 pre-LN transformer layers with block-diagonal attention over 104-token (8 s) windows, then two projections to 2048 |
| Decoder | Qwen3 1.7B: 28 layers, RMSNorm, grouped-query attention with 16 query and 8 KV heads of 128, q/k RMSNorm and RoPE, SwiGLU 6144, tied 8-bit embedding as the output head |
| Weights | Decoder linears and embedding as 8-bit affine groups of 64 (`w = q * scale + bias`); audio tower BF16, converted to FP16 on load |

## Implementation

| Piece | How |
|---|---|
| Audio tower and prompt prefill | GEMMs on the GPU's neural accelerators through the Metal 4 tensor op `matmul2d` (FP16 in, FP32 out); the 8-bit decoder weights are dequantized to FP16 once per batch of up to 8 turns |
| Decoding | An 8-bit matrix-vector kernel: one simdgroup per row, 16 weights per lane per step, every row read once for all turns of the batch (73 GB/s for one turn, 68 GB/s for eight) |
| Everything else | Plain Metal kernels: LayerNorm/RMSNorm, NHWC im2col, windowed and cached attention, q/k norm with RoPE, SwiGLU, argmax |

| Path | Contents |
|---|---|
| [`targets/apple-m6/qwen3_asr_metal.m`](targets/apple-m6/qwen3_asr_metal.m) | Model loading, audio tower, batched prefill and decode |
| [`targets/apple-m6/qwen3_kernels.metal`](targets/apple-m6/qwen3_kernels.metal) | Compute kernels |
| [`targets/generic/server.c`](targets/generic/server.c) | HTTP server and the turn pipeline |
| [`targets/generic/tokenizer.c`](targets/generic/tokenizer.c) | Byte-level BPE decoding |

## Pipeline

1. Diarization produces exclusive speaker intervals. Same-speaker intervals are joined across gaps of at most 1.5 s into turns of at most 30 s.
2. Each turn, padded by 0.25 s and at least 1 s long, is transcribed eight at a time. The model chooses the language.
3. Repairs: a turn containing unexpected Chinese, Japanese or Korean script is decoded again in the clip's main language, and any remaining CJK is dropped. A phrase of one to eight words repeated more than four times in a row is cut to four. New tokens are bounded by turn length.

## Build

```sh
make speech
```

This produces `build/qwen3-asr-server-metal`.

## Prepare the model

Download `model.safetensors`, `vocab.json`, `config.json` and `tokenizer_config.json` from `mlx-community/Qwen3-ASR-1.7B-8bit` into one directory. No conversion step is needed. Speaker turns need the Community-1 checkpoints described in the [diarization guide](../speaker-diarization-community-1/README.md#prepare-the-checkpoints).

## Run

```sh
WHISPER_DIARIZATION_MODELS=/path/to/community1 \
  build/qwen3-asr-server-metal /path/to/qwen3-asr-1.7b-8bit 8091 127.0.0.1
```

Transcribe one file without starting a server:

```sh
WHISPER_DIARIZATION_MODELS=/path/to/community1 \
  build/qwen3-asr-server-metal /path/to/qwen3-asr-1.7b-8bit --wav clip.wav
```

| Endpoint | Behavior |
|---|---|
| `GET /health` | Liveness and model name |
| `POST /v1/audio/transcriptions` | Multipart `file`: a mono 16 kHz WAV, PCM16 or IMA ADPCM, of at most 300 seconds. Returns speaker-labelled segments. |

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_DIARIZATION_MODELS` | required | Directory holding the Community-1 checkpoints |
| `QWEN_ALLOW_CJK` | `0` | Keep CJK script instead of repairing it |
| `QWEN_MAX_REPEAT` | `4` | Longest allowed run of a repeated phrase |
| `QWEN_JOIN_GAP_S` | `1.5` | Largest gap joined within one speaker turn |
| `QWEN_MAX_TURN_S` | `30` | Longest turn sent to the model |

Uploads are read concurrently; transcription runs one clip at a time.

## Checked

Mac mini M6, 16 GB, 2026-12-01.

| Check | Result |
|---|---|
| Log-Mel against the reference | relative RMS 5e-7 |
| Encoder output against the BF16 model | 0.4 % |
| Tokens on the reference clip | all 31 identical to the MLX 8-bit run; a batch of eight gives the same tokens |
| 5-minute clips, end to end | 9–29 s, of which diarization 7–11 s |
