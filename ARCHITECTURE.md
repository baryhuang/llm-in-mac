# Compiler and Runtime Architecture

Status: the repository contains measured Apple Silicon C/Metal implementations
of Qwen3.8-27B, MiniMax-H3, Whisper large-v3-turbo, Qwen3-ASR-1.7B and the
Community-1 speaker diarization. MiniMax-H3 has portable C planners and a
real-weight Apple M3 Pro runtime through tokenizer, 50-layer conditioner, H3,
both VAEs and mux. Its corrected 864×480×124 Turbo-4 functional and visual
smoke gates pass; official full-precision parity and the speed target remain
open. Packing and runtime code still use model adapters; a single declarative
cross-model compiler is not complete.

## Output

```text
checkpoint + tokenizer + workload profile + Mac target profile
                         |
                         v
                  offline compiler
                         |
                         v
       C/Metal executable + packed image
```

Compilation may run long searches. The Mac executes a fixed graph and image. It does not load Python, a training stack, or a general inference framework.

## Components

| Component | Owns |
|---|---|
| Deployment profile | prompt/input schema, output schema, limits, validation data |
| Model adapter | checkpoint import, tokenizer, graph, exact rewrites, numerical oracle |
| Target backend | Metal compute kernels and CPU glue, tensor layout, static memory, CPU/GPU hand-off, threads and mapping policy |
| Runtime | input validation, fixed graph execution, output formatting |

Application labels do not belong in the target backend. Model layer names do not belong in the deployment profile.

## Compile inputs

A release must pin:

- checkpoint, tokenizer, and reference revisions;
- input and output contracts;
- fixed prompt text and variable-field rules;
- Mac model, Apple Silicon chip, GPU core count, Metal version, unified-memory size and macOS version;
- image-size, RSS, swap, latency, and quality gates;
- search, held-out, boundary, and out-of-domain data partitions.

Changing any item creates a new artifact and requires validation again.

## Compile pipeline

1. Validate and pin every input.
2. Import the architecture graph and reference implementation.
3. Apply architecture-preserving rewrites.
4. Choose quantization, layout, and schedules.
5. Emit the packed image and C/Metal runtime configuration.
6. Compare numerical boundaries and task outputs with the reference.
7. Measure memory, swap, cold/warm latency, and output behavior on the Mac.
8. Release only when the declared gates pass.

The runtime does not repeat steps 1-5.

## Prefix state reuse

An agent front end sends a long fixed prefix with every request: the system
turn holding instructions and tool schemas. It is assembled by the client and
arrives only with the request, so it cannot be precomputed offline. It can be
reused at run time if the runtime can checkpoint and rewind its own state.

Two properties put this in the runtime rather than in a serving layer.

First, the state that must be rewound is not uniformly indexable. A hybrid
model mixes per-position attention KV with cumulative recurrent state:
Qwen3.8-27B has sixteen full-attention layers and forty-eight DeltaNet layers.
Position-indexed KV prefix caching, the standard serving technique, covers only
the attention half. The recurrent and convolution state at position `n` is a
cumulative function of every earlier token; it cannot be addressed or truncated
by position, only copied. A checkpoint is therefore a copy of layer-internal
buffers, which requires owning the layer implementation.

Second, which prefix is worth keeping is an application fact, not a property of
the token stream. Nothing in the request tells an engine that one span will
recur across otherwise unrelated conversations. The caller declares the span,
the runtime verifies it is a token prefix of the prompt — a substring need not
tokenize the same way in isolation — and keeps a slot for it.

The Apple M3 Pro Qwen3.8 target keeps two slots. The turn slot is rewritten at
every prompt boundary and serves follow-up turns of the conversation in flight.
The system slot holds the declared prefix and outlives the conversation, so a
new session restores it instead of prefilling instructions and tool schemas
again. Measured against Codex CLI, whose fixed preamble is 10.4 k tokens: the
first session after the model loads prefills it in 235.5 s, and later sessions
in the same workspace restore 10,399 of those tokens and reach first token in
1.7 s. Turns inside a session hit the turn slot and cost 2.9-4.9 s.

The two slots make different correctness bargains, which is the point of having
two. The turn slot copies only the GDN state, because within one conversation
nothing prefills below the boundary and the attention KV there is still the
prefix's own. Stating that requires knowing the target's prefill only ever
writes forward from its start position — a property of this runtime, not an
assumption available about a general engine.

The session slot cannot make that bargain: agent front ends interleave short
side requests with the real turns, and one of those resets the caches. It
therefore mirrors its KV span as well, so a restore rebuilds both halves of the
state. A floor on the declared prefix keeps those side requests from taking the
slot in the first place.

The cost is 158.9 MB of recurrent and convolution state per slot, plus 64 KiB
per position of mirrored KV for the session slot — 765 MB for an
eleven-thousand-token agent preamble — and one partly filled prompt chunk at
the seam where prefill stops to take the checkpoint.

## Model-adapter requirements

- verify tensor names, shapes, data types, and hashes;
- preserve state sharing, local windows, tied weights, and architecture-specific embeddings;
- expose scalar or independent reference values at declared boundaries;
- distinguish exact rewrites from approximate transformations;
- lower every executed operation to backend primitives.

Reading a checkpoint is not model support. Support requires graph execution, reference comparison, target measurements, and workload validation.

## Target-backend requirements

- record the Mac model, chip, CPU and GPU core counts, unified memory, macOS and Metal versions, and page size;
- write Metal kernels for the exact shapes and quantization layouts the graph executes, with CPU reference paths for checking them;
- define matrix order, alignment and block format;
- define which graph regions stay on the CPU and which run on the GPU; account for command-buffer submission, synchronization and copies in unified memory;
- use a bounded arena and fixed state lifetimes;
- define thread partitions and deterministic reductions;
- keep the model image mapped and resident when decode repeatedly visits its weights.

Analytical bandwidth estimates are not benchmark results.

## Artifact contract

```text
generated executable
immutable packed model image
deployment manifest
source and artifact checksums
optional fixed-prefix snapshots
```

Large images may remain separate from the executable for memory mapping and atomic replacement. The target verifies the artifact version and checksum before execution.

The first runtime interface is record-oriented or an embedded C ABI. HTTP serving is outside the runtime core.

## Validation gates

| Level | Required checks |
|---|---|
| Primitive | packing round-trip, kernel differential tests, tails, overflow and alignment |
| Graph | tensor-boundary comparison, rewrite equivalence, cache/state replay |
| Model | token/logit agreement and task metrics for each approximate artifact |
| Target | peak RSS, swap, cold/warm timing, throughput, page faults and reproducibility |

Smoke examples are recorded as smoke examples. They do not establish product quality or safety.

## Repository contract

A released artifact is one pinned model on one pinned Mac. The classification order is fixed — model first, machine second:

```text
tools/                            commands users invoke directly: run, serve, monitor
                                  and compare
compiler/                         offline checkpoint inspection, packing and reference tools;
                                  never required by the deployed runtime
models/<model>/                   model axis: profile, pins, graph record, reference outputs
models/<model>/targets/generic/   portable C code with model-axis logic only (planners,
                                  layouts, schedulers), where present
models/<model>/targets/apple-<chip>/
                                  machine pin, Metal shaders, Objective-C backends, layouts,
                                  and results measured for this model on this Mac
  commands/                       command front ends compiled into build artifacts
  benchmarks/                     target-specific performance harnesses
  validation/                     numerical and low-level debugging programs
tests/                            weight-free C regression tests
```

- The model directory holds everything independent of the target: input profile, checkpoint and tokenizer pins, graph constants, and reference outputs.
- `targets/generic/`, where present, holds portable C source carrying only model-axis logic that the pinned target builds on.
- Each `targets/apple-<chip>/` directory holds everything specific to one model on one Mac: machine pin, CPU/GPU boundary, kernel, layout and schedule choices, and benchmarks measured on that hardware.
- `tools/` is a user interface, not a holding directory for target source. Offline packers belong under `compiler/`; command sources, benchmarks and validation programs live with the model or model-target they exercise.
- Changing the model or the machine creates a new combination that requires its own validation. Results never transfer between combinations.

Cross-model contracts stay in this file. Checkpoints, generated model images, binaries, machine credentials, and access tokens are not committed.

Current model records:

| Model | Measured target |
|---|---|
| [Qwen3.8-27B](models/qwen3.8-27b/) | [Apple M3 Pro](models/qwen3.8-27b/targets/apple-m3-pro/) |
| [MiniMax-H3](models/minimax-h3/) | [Apple M3 Pro](models/minimax-h3/targets/apple-m3-pro/); corrected 864×480×124 N-to-N smoke gate passed, speed and official-parity gates open |
| [Whisper large-v3-turbo](models/whisper-large-v3-turbo/) | [Apple M6](models/whisper-large-v3-turbo/targets/apple-m6/) |
| [Qwen3-ASR-1.7B](models/qwen3-asr-1.7b/) | [Apple M6](models/qwen3-asr-1.7b/targets/apple-m6/) |
| [Speaker diarization (Community-1)](models/speaker-diarization-community-1/) | Apple M6, in the shared speech Metal backend |
