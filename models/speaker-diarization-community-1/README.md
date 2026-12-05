# Speaker diarization (Community-1)

Who spoke when, on the GPU of an Apple Silicon Mac. This is an independent C and Metal port of the inference algorithms of `pyannote/speaker-diarization-community-1`: PyanNet segmentation, WeSpeaker ResNet34 embeddings and VBx clustering. It is not an official pyannote implementation, and no Python is used.

The [Whisper](../whisper-large-v3-turbo/README.md) and [Qwen3-ASR](../qwen3-asr-1.7b/README.md) servers link it to label speakers. It is also built as a standalone command.

## Implementation

| Part | How |
|---|---|
| SincNet, ResNet34 convolutions, LSTM input projections, statistics pooling | Metal 4, in the shared speech backend [`whisper_turbo_metal.m`](../whisper-large-v3-turbo/targets/apple-m6/whisper_turbo_metal.m) |
| Checkpoint reading, audio windows, powerset decoding, PLDA transform, VBx clustering, aggregation | Portable C in [`targets/generic/`](targets/generic/) |

The C pipeline calls the networks through [`network.h`](targets/generic/network.h); the Metal backend implements that interface. Checkpoints are read directly from the published PyTorch and NumPy files.

## Build

```sh
make speech speech-tools
```

This produces `build/diarize-community-metal` and `build/diarization-inspect`.

## Prepare the checkpoints

Obtain access to [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) and place four files in one directory under these names:

| File in the model repository | Name in the checkpoint directory | SHA-256 |
|---|---|---|
| `segmentation/pytorch_model.bin` | `segmentation-pytorch_model.bin` | `7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e` |
| `embedding/pytorch_model.bin` | `embedding-pytorch_model.bin` | `6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929` |
| `plda/xvec_transform.npz` | `plda-xvec_transform.npz` | `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f` |
| `plda/plda.npz` | `plda-plda.npz` | `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255` |

The pinned model revision is `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`. `build/diarization-inspect CHECKPOINT.bin` lists the tensors of a checkpoint.

## Run

```sh
build/diarize-community-metal /path/to/community1 clip.wav
```

The input is a mono PCM16 16 kHz WAV of at most 300 seconds. The command prints the exclusive speaker intervals as JSON. A 5-minute clip takes about 11 seconds on a Mac mini M6.

## Licenses

[`targets/generic/cluster.c`](targets/generic/cluster.c) and the diarization networks in the Metal backend derive from Apache-2.0 work and are distributed under the [Apache License 2.0](LICENSE-Apache-2.0.txt); the other files use the repository's MIT license. Sources, authors and the model license are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). The model weights are provided by pyannote under CC BY 4.0 with access conditions, and are not included here.
