# Tests

```sh
make test
```

This command builds and runs the weight-free C regression tests. It needs a C11 compiler and Make; it does not download a checkpoint or use the GPU.

| Test | Checks |
|---|---|
| `qwen38_safetensors_test.c` | tensor lookup by exact name, header-only lookup, and rejection of truncated payloads |
| `qwen38_sha256_test.c` | SHA-256 against a known digest |
| `qwen38_sampler_test.c` | greedy, top-k, top-p, min-p, presence penalty, and seeded determinism |
| `minimax_h3_test.c` | generic geometry, layout and scheduler |
| `minimax_h3_m3_aot_test.c` | Turbo-4 ahead-of-time layout |
| `minimax_h3_m3_tree_test.c` | hierarchical video tree |
| `minimax_h3_m3_cache_test.c` | branch-cache layout and schedule |
| `minimax_h3_m3_sparse_test.c` | sparse projection plan |
| `minimax_h3_m3_selector_test.c` | temporal leaf selector |
| `whisper_turbo_alignment_test.c` | DTW word alignment, bounds, speaker labels, and text preservation |
| `whisper_turbo_search_test.c` | quality gates, bounded beam search, sampling fallback, and cancellation |
| `whisper_turbo_http_test.c` | multipart parsing, authentication, response formats, limits, overload, and timeouts |
| `whisper_turbo_diarized_api_test.c` | diarization request options and JSON, text, and SSE response schemas |
| `diarization_pipeline_test.c` | speaker-count decisions with missing or sparse embeddings |

## Tests that need model images and Metal

```sh
make qwen38-m3-api-state-test qwen38-m3-prefill-parity-test
build/qwen38-m3-api-state-test <model-directory> build/qwen38-m3-q4.metallib
build/qwen38-m3-prefill-parity-test <model-directory> build/qwen38-m3-q4.metallib
```

These exercise the resident API state machine and bitwise parity between batched prefill and one-token decode on the packed Qwen3.8 images.

`whisper_turbo_http_model_test.c` drives a running speech server with a real recording. Build it with `make speech-tools`, start a server, then run `build/whisper-turbo-http-model-test PORT clip.wav`.
