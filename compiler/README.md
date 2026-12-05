# Offline compiler

`compiler/` contains code that runs before deployment. It may inspect checkpoints, search formats and emit immutable runtime images. None of it is required by the deployed inference process.

## Qwen3.8-27B / Apple M3 Pro

[`qwen3.8-27b/apple-m3-pro/`](qwen3.8-27b/apple-m3-pro/) contains the complete target image compiler:

| Entry | Output / responsibility |
|---|---|
| `qwen38_compile_runtime_images.sh` | Verifies three checkpoint shards and orchestrates the base runtime-image build |
| `qwen38_m3_global_pack.c` | `global.q38global` |
| `qwen38_m3_pack.c` | DeltaNet-layer `.q38delta` images |
| `qwen38_m3_attention_pack.c` | Full-attention and MTP-layer `.q38att` images |
| `qwen38_tokenizer_pack.c` | `tokenizer.q38tok` |
| `qwen38_mtp_pack.c` | `mtp.q38mtp` |
| `qwen38_safetensors_inspect.c` | Source checkpoint tensor/offset inspection |

The public compile procedure and pinned hashes are in the [target guide](../models/qwen3.8-27b/targets/apple-m3-pro/README.md).

## Speech models

| Entry | Output / responsibility |
|---|---|
| [`whisper-large-v3-turbo/whisper_turbo_import_ggml.c`](whisper-large-v3-turbo/whisper_turbo_import_ggml.c) | Converts the published GGML large-v3-turbo model to the `WHTRBO01` INT8 runtime image |
| [`speaker-diarization-community-1/diarization_inspect.c`](speaker-diarization-community-1/diarization_inspect.c) | Lists the tensors of a Community-1 checkpoint |

Qwen3-ASR-1.7B reads its MLX checkpoint as stored and needs no packing step. Build both tools with `make speech-tools`.

## MiniMax-H3 / Apple M3 Pro

[`minimax-h3/apple-m3-pro/`](minimax-h3/apple-m3-pro/) contains the remote safetensors reader, Q4 layer packer and inspectors, and the Metal pipeline-archive builder. See its [README](minimax-h3/apple-m3-pro/README.md) and the [target guide](../models/minimax-h3/targets/apple-m3-pro/README.md).
