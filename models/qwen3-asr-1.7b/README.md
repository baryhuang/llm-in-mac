# Qwen3-ASR-1.7B

Multilingual speech-to-text with speaker labels, on the GPU of an Apple Silicon Mac. The audio tower and the Qwen3 decoder run in Objective-C and Metal 4; speaker turns come from the [Community-1 diarization](../speaker-diarization-community-1/README.md). No Python.

## Target

| Property | Value |
|---|---|
| Machine | Written on a Mac mini (Apple M6, 16 GB); measured on a Mac Studio M5 Max and a Mac Studio M1 Max too, see [Measured on three Macs](#measured-on-three-macs) |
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
| Decoding | An 8-bit matrix-vector kernel: each simdgroup handles two rows (`qmv2`), 16 weights per lane per step, every row read once for all turns of the batch, so each activation is read once per pair of rows |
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

Uploads are read concurrently; transcription runs one clip at a time. To use more of a large GPU, run several servers on different ports (see below).

### Per-machine settings

The defaults are chosen by the GPU's name; every setting gives the same transcript.

| Variable | Default | Purpose |
|---|---|---|
| `Q3_GEMM_TILE=TMxTNsSG` | `64x32s4`; `32x16s1` on an M1 | `matmul2d` tile of the audio tower and prefill GEMMs. On an M1 Max the small tile reaches 6.5 TFLOPS instead of 5.3 |
| `Q3_QMV_ROWS` | `2` | Rows per simdgroup in the 8-bit decode kernel; 2 is fastest on the M5 Max, M6 and M1 Max |
| `DIAR_SEG_BATCH`, `DIAR_EMB_BATCH` | `64`, `8` | Diarization windows segmented / embedded per GPU batch |
| `DIAR_IMPLICIT`, `DIAR_NO_IMPLICIT` | implicit GEMM on, off on an M1 | ResNet stages 0–1 as an implicit GEMM instead of im2col + GEMM |
| `DIAR_GEMM_TILE=TMxTNsSG` | by output width; `32x32s1` on an M1 | Tile of the diarization ResNet GEMMs |
| `Q3_PROFILE`, `DIAR_PROFILE` | off | Stage timings on stderr |

`build/qwen3-asr-server-metal MODEL_DIR --bench` times the decode kernel. With `Q3_BENCH_GEMM=1` it times every compiled tile on the engine's GEMM shapes (TFLOPS); with `Q3_BENCH_GEMM=d` on a decode step's shapes (GB/s). Run it before choosing settings for a new machine.

## Checked

Mac mini M6, 16 GB, 2026-12-01.

| Check | Result |
|---|---|
| Log-Mel against the reference | relative RMS 5e-7 |
| Encoder output against the BF16 model | 0.4 % |
| Tokens on the reference clip | all 31 identical to the MLX 8-bit run; a batch of eight gives the same tokens |
| 5-minute clips, end to end | 9–29 s, of which diarization 7–11 s (before the tuning below) |

## Measured on three Macs

2026-12-04 and 2026-12-05. The same weights and 36 five-minute recordings of noisy, code-switched Spanish/English conversation, sent as a client sends them (IMA ADPCM WAV). Single stream is one request at a time; throughput is a load test with two requests in flight per server.

| | Mac Studio M5 Max | Mac mini M6 | Mac Studio M1 Max |
|---|---|---|---|
| GPU cores, memory | 32, 36 GB | 12, 16 GB | 24, 32 GB |
| Transcripts | identical | identical | identical |
| One clip, single stream | 4.1 s | 9.7 s | 11.4 s |
| 1 server | 879 clips/h | 377 clips/h | 311 clips/h |
| 2 servers | — | **403 clips/h** | **370 clips/h** |
| 3 servers | **1,206 clips/h** | 243 clips/h (16 GB runs out) | 356 clips/h |

A fourth server on the M5 Max adds nothing (1,205 clips/h). Three Mac minis at two servers each (1,209 clips/h) match one M5 Max. The M1 Max has twice the M6's GPU cores and memory and is still 8 % behind it: its GPU has no neural accelerators, so `matmul2d` reaches 5–7 TFLOPS on these shapes against 33–40 on the M5 Max.

What the tuning changed, with byte-identical output (all 36 transcripts):

| Machine | Before | After | Changes |
|---|---|---|---|
| M5 Max | 7.1 s a clip; 506 / 801 clips/h (1 / 3 servers) | 4.1 s; 879 / 1,206 | Diarization batched on the GPU, implicit-GEMM ResNet stages 0–1, deferred batch norms, two-row decode kernel |
| M6 | 13.3 s; 264 / 314 clips/h (1 / 2 servers) | 9.7 s; 377 / 403 | The same build |
| M1 Max | 13.2 s; 269 / 301 clips/h (1 / 2 servers) | 11.4 s; 311 / 370 | M1 only: im2col + GEMM for the ResNet, 32x32 diarization tile, 32x16 Qwen3 GEMM tile |

On the M1 Max, decoding is 45 % of a clip: the 8-bit matrix-vector kernel reads about 60 GB/s of weights with eight turns. An FP16 GEMM on an 8x16 tile would read the equivalent of 70–135 GB/s, at 3.4 GB more memory per server and with tokens no longer identical to the 8-bit kernel's. That is not built.

The diarization changes are described in the [Community-1 guide](../speaker-diarization-community-1/README.md#gpu-batching).
