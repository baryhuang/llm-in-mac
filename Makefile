CC ?= cc

CPPFLAGS ?=
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
LDFLAGS ?=
LDLIBS ?= -pthread

BUILD_DIR := build
QWEN38_M3 := models/qwen3.8-27b/targets/apple-m3-pro
QWEN38_COMPILER := compiler/qwen3.8-27b/apple-m3-pro
QWEN38_M3_AIR := $(BUILD_DIR)/qwen38-m3-q4.air
QWEN38_M3_DELTANET_AIR := $(BUILD_DIR)/qwen38-m3-deltanet.air
QWEN38_M3_LAYER_AIR := $(BUILD_DIR)/qwen38-m3-layer.air
QWEN38_M3_ATTENTION_AIR := $(BUILD_DIR)/qwen38-m3-attention.air
QWEN38_M3_GLOBAL_AIR := $(BUILD_DIR)/qwen38-m3-global.air
QWEN38_M3_PREFILL_AIR := $(BUILD_DIR)/qwen38-m3-prefill.air
QWEN38_M3_METALLIB := $(BUILD_DIR)/qwen38-m3-q4.metallib
QWEN38_M3_RUNTIME_OBJECT := $(BUILD_DIR)/qwen38-m3.o
QWEN38_M3_BENCH_OBJECT := $(BUILD_DIR)/qwen38-m3-mlp-bench.o
QWEN38_M3_BENCH := $(BUILD_DIR)/qwen38-m3-mlp-bench
QWEN38_M3_DELTANET_OBJECT := $(BUILD_DIR)/qwen38-m3-deltanet.o
QWEN38_M3_DELTANET_BENCH_OBJECT := $(BUILD_DIR)/qwen38-m3-deltanet-bench.o
QWEN38_M3_DELTANET_BENCH := $(BUILD_DIR)/qwen38-m3-deltanet-bench
QWEN38_M3_LAYER_OBJECT := $(BUILD_DIR)/qwen38-m3-layer.o
QWEN38_M3_LAYER_BENCH_OBJECT := $(BUILD_DIR)/qwen38-m3-layer-bench.o
QWEN38_M3_LAYER_BENCH := $(BUILD_DIR)/qwen38-m3-layer-bench
QWEN38_M3_ATTENTION_OBJECT := $(BUILD_DIR)/qwen38-m3-attention.o
QWEN38_M3_ATTENTION_BENCH_OBJECT := $(BUILD_DIR)/qwen38-m3-attention-bench.o
QWEN38_M3_ATTENTION_BENCH := $(BUILD_DIR)/qwen38-m3-attention-bench
QWEN38_IMPORT := models/qwen3.8-27b/import
QWEN38_SAFETENSORS_INSPECT := $(BUILD_DIR)/qwen38-safetensors-inspect
QWEN38_SAFETENSORS_TEST := $(BUILD_DIR)/qwen38-safetensors-test
QWEN38_SHA256_TEST := $(BUILD_DIR)/qwen38-sha256-test
QWEN38_M3_PACK := $(BUILD_DIR)/qwen38-m3-pack
QWEN38_M3_ATTENTION_PACK := $(BUILD_DIR)/qwen38-m3-attention-pack
QWEN38_M3_GLOBAL_PACK := $(BUILD_DIR)/qwen38-m3-global-pack
QWEN38_M3_OMLX_EXPORT := $(BUILD_DIR)/qwen38-m3-export-omlx
QWEN38_MTP_PACK := $(BUILD_DIR)/qwen38-mtp-pack
QWEN38_M3_DECODE_OBJECT := $(BUILD_DIR)/qwen38-m3-decode.o
QWEN38_M3_DECODE_CLI_OBJECT := $(BUILD_DIR)/qwen38-m3-decode-cli.o
QWEN38_M3_DECODE := $(BUILD_DIR)/qwen38-m3-decode
QWEN38_TOKENIZER_PACK := $(BUILD_DIR)/qwen38-tokenizer-pack
QWEN38_TOKENIZER_OBJECT := $(BUILD_DIR)/qwen38-tokenizer.o
QWEN38_TOKENIZER_CLI_OBJECT := $(BUILD_DIR)/qwen38-tokenizer-cli.o
QWEN38_TOKENIZER_CLI := $(BUILD_DIR)/qwen38-tokenizer
QWEN38_SAMPLER_OBJECT := $(BUILD_DIR)/qwen38-sampler.o
QWEN38_M3_GENERATE_OBJECT := $(BUILD_DIR)/qwen38-m3-generate-cli.o
QWEN38_M3_GENERATE := $(BUILD_DIR)/qwen38-m3-generate
QWEN38_M3_CHAT_OBJECT := $(BUILD_DIR)/qwen38-m3-chat-cli.o
QWEN38_M3_CHAT := $(BUILD_DIR)/qwen38-m3-chat
QWEN38_SAMPLER_TEST := $(BUILD_DIR)/qwen38-sampler-test
QWEN38_M3_API_STATE_TEST := $(BUILD_DIR)/qwen38-m3-api-state-test
QWEN38_M3_PREFILL_PARITY_TEST := $(BUILD_DIR)/qwen38-m3-prefill-parity-test
MINIMAX_H3_GENERIC := models/minimax-h3/targets/generic
MINIMAX_H3_COMPILER := compiler/minimax-h3/apple-m3-pro
MINIMAX_H3_TEST := $(BUILD_DIR)/minimax-h3-test
MINIMAX_H3_REMOTE_INSPECT := $(BUILD_DIR)/minimax-h3-remote-inspect
MINIMAX_H3_Q4_LAYER_INSPECT := $(BUILD_DIR)/minimax-h3-q4-layer-inspect
MINIMAX_H3_TOKENIZER_PACK := $(BUILD_DIR)/minimax-h3-tokenizer-pack
MINIMAX_H3_TOKENIZER_OBJECT := $(BUILD_DIR)/minimax-h3-tokenizer.o
MINIMAX_H3_TOKENIZER_CLI_OBJECT := $(BUILD_DIR)/minimax-h3-tokenizer-cli.o
MINIMAX_H3_TOKENIZER_CLI := $(BUILD_DIR)/minimax-h3-tokenizer
MINIMAX_H3_TOKENIZER_IMAGE := $(BUILD_DIR)/minimax-h3-tokenizer.h3tok
MINIMAX_H3_M3 := models/minimax-h3/targets/apple-m3-pro
MINIMAX_H3_M3_AOT_TEST := $(BUILD_DIR)/minimax-h3-m3-aot-test
MINIMAX_H3_M3_TREE_TEST := $(BUILD_DIR)/minimax-h3-m3-tree-test
MINIMAX_H3_M3_CACHE_TEST := $(BUILD_DIR)/minimax-h3-m3-cache-test
MINIMAX_H3_M3_SPARSE_TEST := $(BUILD_DIR)/minimax-h3-m3-sparse-test
MINIMAX_H3_M3_SELECTOR_TEST := $(BUILD_DIR)/minimax-h3-m3-selector-test
MINIMAX_H3_M3_ATTENTION_AIR := $(BUILD_DIR)/minimax-h3-m3-attention.air
MINIMAX_H3_M3_ATTENTION_METALLIB := $(BUILD_DIR)/minimax-h3-m3-attention.metallib
MINIMAX_H3_M3_PIPELINE_ARCHIVE_TOOL := $(BUILD_DIR)/minimax-h3-m3-pipeline-archive
MINIMAX_H3_M3_PIPELINE_ARCHIVE := $(BUILD_DIR)/minimax-h3-m3-attention.mtlarchive
MINIMAX_H3_M3_ATTENTION_OBJECT := $(BUILD_DIR)/minimax-h3-m3-attention.o
MINIMAX_H3_M3_ATTENTION_BENCH_OBJECT := $(BUILD_DIR)/minimax-h3-m3-attention-bench.o
MINIMAX_H3_M3_ATTENTION_BENCH := $(BUILD_DIR)/minimax-h3-m3-attention-bench
MINIMAX_H3_M3_DENSE_ATTENTION_BENCH := $(BUILD_DIR)/minimax-h3-m3-dense-attention-bench
MINIMAX_H3_M3_ROPE_BENCH := $(BUILD_DIR)/minimax-h3-m3-rope-bench
MINIMAX_H3_M3_VAE_GEMM_BENCH := $(BUILD_DIR)/minimax-h3-m3-vae-gemm-bench
MINIMAX_H3_M3_VAE_ATTENTION_BENCH := $(BUILD_DIR)/minimax-h3-m3-vae-attention-bench
MINIMAX_H3_M3_GEMM_OBJECT := $(BUILD_DIR)/minimax-h3-m3-gemm.o
MINIMAX_H3_M3_GEMM_BENCH_OBJECT := $(BUILD_DIR)/minimax-h3-m3-gemm-bench.o
MINIMAX_H3_M3_GEMM_BENCH := $(BUILD_DIR)/minimax-h3-m3-gemm-bench
MINIMAX_H3_M3_Q8_GEMM_BENCH_OBJECT := $(BUILD_DIR)/minimax-h3-m3-q8-gemm-bench.o
MINIMAX_H3_M3_Q8_GEMM_BENCH := $(BUILD_DIR)/minimax-h3-m3-q8-gemm-bench
MINIMAX_H3_M3_REAL_GEMM_OBJECT := $(BUILD_DIR)/minimax-h3-m3-real-gemm.o
MINIMAX_H3_M3_REAL_GEMM := $(BUILD_DIR)/minimax-h3-m3-real-gemm
MINIMAX_H3_M3_E2E_OBJECT := $(BUILD_DIR)/minimax-h3-m3-e2e.o
MINIMAX_H3_M3_E2E_CLI_OBJECT := $(BUILD_DIR)/minimax-h3-m3-e2e-cli.o
MINIMAX_H3_M3_E2E := $(BUILD_DIR)/minimax-h3-m3-e2e

WHISPER_TURBO_GENERIC := models/whisper-large-v3-turbo/targets/generic
WHISPER_TURBO_SERVER := $(WHISPER_TURBO_GENERIC)/server
WHISPER_TURBO_M6 := models/whisper-large-v3-turbo/targets/apple-m6
WHISPER_TURBO_COMPILER := compiler/whisper-large-v3-turbo
DIARIZATION_GENERIC := models/speaker-diarization-community-1/targets/generic
DIARIZATION_COMPILER := compiler/speaker-diarization-community-1
QWEN3_ASR_GENERIC := models/qwen3-asr-1.7b/targets/generic
QWEN3_ASR_M6 := models/qwen3-asr-1.7b/targets/apple-m6
SPEECH_BUILD := $(BUILD_DIR)/speech
SPEECH_INCLUDES := -I$(WHISPER_TURBO_SERVER) -I$(WHISPER_TURBO_GENERIC) \
	-I$(DIARIZATION_GENERIC) -I$(QWEN3_ASR_GENERIC) -I$(SPEECH_BUILD)
SPEECH_CFLAGS ?= -O2 -std=c11
SPEECH_FRAMEWORKS := -framework Metal -framework Foundation -lz -lpthread
WHISPER_TURBO_SERVER_METAL := $(BUILD_DIR)/whisper-turbo-server-metal
QWEN3_ASR_SERVER_METAL := $(BUILD_DIR)/qwen3-asr-server-metal
DIARIZE_COMMUNITY_METAL := $(BUILD_DIR)/diarize-community-metal
WHISPER_TURBO_IMPORT_GGML := $(BUILD_DIR)/whisper-turbo-import-ggml
DIARIZATION_INSPECT := $(BUILD_DIR)/diarization-inspect
WHISPER_TURBO_ALIGNMENT_TEST := $(BUILD_DIR)/whisper-turbo-alignment-test
WHISPER_TURBO_SEARCH_TEST := $(BUILD_DIR)/whisper-turbo-search-test
WHISPER_TURBO_HTTP_TEST := $(BUILD_DIR)/whisper-turbo-http-test
WHISPER_TURBO_HTTP_MODEL_TEST := $(BUILD_DIR)/whisper-turbo-http-model-test
WHISPER_TURBO_DIARIZED_API_TEST := $(BUILD_DIR)/whisper-turbo-diarized-api-test
DIARIZATION_PIPELINE_TEST := $(BUILD_DIR)/diarization-pipeline-test
SPEECH_TESTS := $(WHISPER_TURBO_ALIGNMENT_TEST) $(WHISPER_TURBO_SEARCH_TEST) \
	$(WHISPER_TURBO_HTTP_TEST) $(WHISPER_TURBO_DIARIZED_API_TEST) \
	$(DIARIZATION_PIPELINE_TEST)

.PHONY: speech speech-tools \
	all \
	clean \
	minimax-h3-m3-attention-bench \
	minimax-h3-m3-dense-attention-bench \
	minimax-h3-m3-rope-bench \
	minimax-h3-m3-vae-gemm-bench \
	minimax-h3-m3-vae-attention-bench \
	minimax-h3-m3-gemm-bench \
	minimax-h3-m3-q8-gemm-bench \
	minimax-h3-m3-pipeline-archive \
	minimax-h3-m3-e2e \
	minimax-h3-tools \
	qwen38-m3-bench \
	qwen38-m3-deltanet-bench \
	qwen38-m3-layer-bench \
	qwen38-m3-attention-bench \
	qwen38-m3-decode \
	qwen38-m3-generate \
	qwen38-m3-chat \
	qwen38-m3-api-state-test \
	qwen38-m3-prefill-parity-test \
	qwen38-tools \
	test \
	qwen38-mtp-pack

all: qwen38-m3-generate qwen38-m3-chat qwen38-tools qwen38-mtp-pack \
	minimax-h3-m3-e2e minimax-h3-tools \
	speech speech-tools

speech: $(WHISPER_TURBO_SERVER_METAL) $(QWEN3_ASR_SERVER_METAL) \
	$(DIARIZE_COMMUNITY_METAL)

speech-tools: $(WHISPER_TURBO_IMPORT_GGML) $(DIARIZATION_INSPECT) \
	$(WHISPER_TURBO_HTTP_MODEL_TEST)

qwen38-m3-bench: $(QWEN38_M3_BENCH) $(QWEN38_M3_METALLIB)
	$(QWEN38_M3_BENCH) $(QWEN38_M3_METALLIB)

qwen38-m3-deltanet-bench: $(QWEN38_M3_DELTANET_BENCH) $(QWEN38_M3_METALLIB)
	$(QWEN38_M3_DELTANET_BENCH) $(QWEN38_M3_METALLIB)

qwen38-m3-layer-bench: $(QWEN38_M3_LAYER_BENCH) $(QWEN38_M3_METALLIB)

qwen38-m3-attention-bench: $(QWEN38_M3_ATTENTION_BENCH) \
	$(QWEN38_M3_METALLIB)

qwen38-m3-decode: $(QWEN38_M3_DECODE) $(QWEN38_M3_METALLIB)

qwen38-m3-generate: $(QWEN38_M3_GENERATE) $(QWEN38_M3_METALLIB)

qwen38-m3-chat: $(QWEN38_M3_CHAT) $(QWEN38_M3_METALLIB)

minimax-h3-m3-attention-bench: $(MINIMAX_H3_M3_ATTENTION_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_ATTENTION_BENCH) $(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-dense-attention-bench: $(MINIMAX_H3_M3_DENSE_ATTENTION_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_DENSE_ATTENTION_BENCH) \
		$(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-rope-bench: $(MINIMAX_H3_M3_ROPE_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_ROPE_BENCH) $(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-vae-gemm-bench: $(MINIMAX_H3_M3_VAE_GEMM_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_VAE_GEMM_BENCH) $(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-vae-attention-bench: $(MINIMAX_H3_M3_VAE_ATTENTION_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_VAE_ATTENTION_BENCH) \
		$(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-gemm-bench: $(MINIMAX_H3_M3_GEMM_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_GEMM_BENCH) $(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-q8-gemm-bench: $(MINIMAX_H3_M3_Q8_GEMM_BENCH) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)

minimax-h3-m3-pipeline-archive: $(MINIMAX_H3_M3_PIPELINE_ARCHIVE)

minimax-h3-m3-e2e: $(MINIMAX_H3_M3_E2E) \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB) $(MINIMAX_H3_TOKENIZER_PACK)

minimax-h3-tools: $(MINIMAX_H3_REMOTE_INSPECT) \
	$(MINIMAX_H3_Q4_LAYER_INSPECT) $(MINIMAX_H3_TOKENIZER_PACK) \
	$(MINIMAX_H3_TOKENIZER_CLI)

# Needs the packed model directory and metallib, so it is not part of the
# weight-free `test` target. Run it manually:
#   build/qwen38-m3-api-state-test <model-directory> <metallib>
qwen38-m3-api-state-test: $(QWEN38_M3_API_STATE_TEST) $(QWEN38_M3_METALLIB)

# Live bitwise parity between batched prefill and one-token decode. Run:
#   build/qwen38-m3-prefill-parity-test <model-directory> <metallib>
qwen38-m3-prefill-parity-test: $(QWEN38_M3_PREFILL_PARITY_TEST) \
	$(QWEN38_M3_METALLIB)

qwen38-mtp-pack: $(QWEN38_MTP_PACK)

qwen38-tools: $(QWEN38_SAFETENSORS_INSPECT) $(QWEN38_M3_PACK) \
	$(QWEN38_M3_ATTENTION_PACK) $(QWEN38_M3_GLOBAL_PACK) \
	$(QWEN38_M3_OMLX_EXPORT) $(QWEN38_TOKENIZER_PACK) \
	$(QWEN38_TOKENIZER_CLI)

test: $(SPEECH_TESTS) \
	$(QWEN38_SAFETENSORS_TEST) $(QWEN38_SHA256_TEST) \
	$(QWEN38_SAMPLER_TEST) $(MINIMAX_H3_TEST) $(MINIMAX_H3_M3_AOT_TEST) \
	$(MINIMAX_H3_M3_TREE_TEST) $(MINIMAX_H3_M3_CACHE_TEST) \
	$(MINIMAX_H3_M3_SPARSE_TEST) $(MINIMAX_H3_M3_SELECTOR_TEST)
	$(QWEN38_SAFETENSORS_TEST)
	$(QWEN38_SHA256_TEST)
	$(QWEN38_SAMPLER_TEST)
	$(MINIMAX_H3_TEST)
	$(MINIMAX_H3_M3_AOT_TEST)
	$(MINIMAX_H3_M3_TREE_TEST)
	$(MINIMAX_H3_M3_CACHE_TEST)
	$(MINIMAX_H3_M3_SPARSE_TEST)
	$(MINIMAX_H3_M3_SELECTOR_TEST)
	$(WHISPER_TURBO_ALIGNMENT_TEST)
	$(WHISPER_TURBO_SEARCH_TEST)
	$(WHISPER_TURBO_HTTP_TEST)
	$(WHISPER_TURBO_DIARIZED_API_TEST)
	$(DIARIZATION_PIPELINE_TEST)

$(MINIMAX_H3_TEST): tests/minimax_h3_test.c \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) \
		tests/minimax_h3_test.c $(MINIMAX_H3_GENERIC)/minimax_h3.c \
		-o $@ $(LDFLAGS) -lm

$(MINIMAX_H3_REMOTE_INSPECT): \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_inspect.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_COMPILER) \
		$(MINIMAX_H3_COMPILER)/minimax_h3_remote_inspect.c \
		$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
		-o $@ $(LDFLAGS) -lcurl

$(MINIMAX_H3_Q4_LAYER_INSPECT): \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer_inspect.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.h \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_COMPILER) \
		$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer_inspect.c \
		$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.c \
		$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
		-o $@ $(LDFLAGS) -lcurl

$(MINIMAX_H3_TOKENIZER_PACK): $(QWEN38_COMPILER)/qwen38_tokenizer_pack.c \
	$(QWEN38_M3)/qwen38_tokenizer.h \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMINIMAX_H3_TOKENIZER_PROFILE \
		-I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_tokenizer_pack.c \
		$(QWEN38_IMPORT)/qwen38_sha256.c -o $@

$(MINIMAX_H3_TOKENIZER_OBJECT): $(QWEN38_M3)/qwen38_tokenizer.c \
	$(QWEN38_M3)/qwen38_tokenizer.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMINIMAX_H3_TOKENIZER_PROFILE \
		-I$(QWEN38_M3) -c $< -o $@

$(MINIMAX_H3_TOKENIZER_CLI_OBJECT): \
	$(QWEN38_M3)/validation/qwen38_tokenizer.c \
	$(QWEN38_M3)/qwen38_tokenizer.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMINIMAX_H3_TOKENIZER_PROFILE \
		-I$(QWEN38_M3) -c $< -o $@

$(MINIMAX_H3_TOKENIZER_CLI): $(MINIMAX_H3_TOKENIZER_OBJECT) \
	$(MINIMAX_H3_TOKENIZER_CLI_OBJECT)
	$(CC) $^ -o $@ -framework CoreFoundation -licucore

$(MINIMAX_H3_M3_AOT_TEST): tests/minimax_h3_m3_aot_test.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_aot.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_aot.h \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		tests/minimax_h3_m3_aot_test.c $(MINIMAX_H3_M3)/minimax_h3_m3_aot.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c -o $@ $(LDFLAGS) -lm

$(MINIMAX_H3_M3_TREE_TEST): tests/minimax_h3_m3_tree_test.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.h \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		tests/minimax_h3_m3_tree_test.c $(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c -o $@ $(LDFLAGS) -lm

$(MINIMAX_H3_M3_CACHE_TEST): tests/minimax_h3_m3_cache_test.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_cache.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_cache.h \
	$(MINIMAX_H3_M3)/minimax_h3_m3_aot.h $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		tests/minimax_h3_m3_cache_test.c $(MINIMAX_H3_M3)/minimax_h3_m3_cache.c \
		-o $@ $(LDFLAGS)

$(MINIMAX_H3_M3_SPARSE_TEST): tests/minimax_h3_m3_sparse_test.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_sparse.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_sparse.h \
	$(MINIMAX_H3_M3)/minimax_h3_m3_cache.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_cache.h \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		tests/minimax_h3_m3_sparse_test.c \
		$(MINIMAX_H3_M3)/minimax_h3_m3_sparse.c \
		$(MINIMAX_H3_M3)/minimax_h3_m3_cache.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c -o $@ $(LDFLAGS) -lm

$(MINIMAX_H3_M3_SELECTOR_TEST): tests/minimax_h3_m3_selector_test.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_selector.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_selector.h \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.h \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		tests/minimax_h3_m3_selector_test.c \
		$(MINIMAX_H3_M3)/minimax_h3_m3_selector.c \
		$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c -o $@ $(LDFLAGS) -lm

$(MINIMAX_H3_M3_ATTENTION_AIR): $(MINIMAX_H3_M3)/minimax_h3_attention.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(MINIMAX_H3_M3_ATTENTION_METALLIB): $(MINIMAX_H3_M3_ATTENTION_AIR)
	xcrun -sdk macosx metallib $< -o $@

$(MINIMAX_H3_M3_PIPELINE_ARCHIVE_TOOL): \
	$(MINIMAX_H3_COMPILER)/minimax_h3_m3_pipeline_archive.m
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc $< -o $@ \
		-framework Foundation -framework Metal

$(MINIMAX_H3_M3_PIPELINE_ARCHIVE): \
	$(MINIMAX_H3_M3_PIPELINE_ARCHIVE_TOOL) $(MINIMAX_H3_M3_ATTENTION_METALLIB)
	$(MINIMAX_H3_M3_PIPELINE_ARCHIVE_TOOL) \
		$(MINIMAX_H3_M3_ATTENTION_METALLIB) $@

$(MINIMAX_H3_M3_ATTENTION_OBJECT): \
	$(MINIMAX_H3_M3)/minimax_h3_m3_attention.m \
	$(MINIMAX_H3_M3)/minimax_h3_m3_attention.h \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.h $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) -c $< -o $@

$(MINIMAX_H3_M3_ATTENTION_BENCH_OBJECT): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_attention_bench.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_attention.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_M3) -c $< -o $@

$(MINIMAX_H3_M3_ATTENTION_BENCH): $(MINIMAX_H3_M3_ATTENTION_OBJECT) \
	$(MINIMAX_H3_M3_ATTENTION_BENCH_OBJECT) \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c $(MINIMAX_H3_GENERIC)/minimax_h3.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_GENERIC) -I$(MINIMAX_H3_M3) \
		$(MINIMAX_H3_M3_ATTENTION_OBJECT) \
		$(MINIMAX_H3_M3_ATTENTION_BENCH_OBJECT) \
		$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c -o $@ \
		-framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_DENSE_ATTENTION_BENCH): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_dense_attention_bench.m \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc $< \
		-o $@ -framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_ROPE_BENCH): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_rope_bench.m \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB) \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(MINIMAX_H3_GENERIC) $< $(MINIMAX_H3_GENERIC)/minimax_h3.c \
		-o $@ -framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_VAE_GEMM_BENCH): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_vae_gemm_bench.m \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc $< \
		-o $@ -framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_VAE_ATTENTION_BENCH): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_vae_attention_bench.m \
	$(MINIMAX_H3_M3_ATTENTION_METALLIB)
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc $< \
		-o $@ -framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_GEMM_OBJECT): \
	$(MINIMAX_H3_M3)/minimax_h3_m3_gemm.m \
	$(MINIMAX_H3_M3)/minimax_h3_m3_gemm.h \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(MINIMAX_H3_M3) -I$(MINIMAX_H3_COMPILER) -c $< -o $@

$(MINIMAX_H3_M3_GEMM_BENCH_OBJECT): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_gemm_bench.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_gemm.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_M3) -c $< -o $@

$(MINIMAX_H3_M3_GEMM_BENCH): $(MINIMAX_H3_M3_GEMM_OBJECT) \
	$(MINIMAX_H3_M3_GEMM_BENCH_OBJECT)
	$(CC) $(MINIMAX_H3_M3_GEMM_OBJECT) \
		$(MINIMAX_H3_M3_GEMM_BENCH_OBJECT) -o $@ \
		-framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_Q8_GEMM_BENCH_OBJECT): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_q8_gemm_bench.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_gemm.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_M3) -c $< -o $@

$(MINIMAX_H3_M3_Q8_GEMM_BENCH): $(MINIMAX_H3_M3_GEMM_OBJECT) \
	$(MINIMAX_H3_M3_Q8_GEMM_BENCH_OBJECT)
	$(CC) $(MINIMAX_H3_M3_GEMM_OBJECT) \
		$(MINIMAX_H3_M3_Q8_GEMM_BENCH_OBJECT) -o $@ \
		-framework Foundation -framework Metal -lm

$(MINIMAX_H3_M3_REAL_GEMM_OBJECT): \
	$(MINIMAX_H3_M3)/benchmarks/minimax_h3_m3_real_gemm.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_gemm.h \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.h \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_M3) \
		-I$(MINIMAX_H3_COMPILER) -c $< -o $@

$(MINIMAX_H3_M3_REAL_GEMM): $(MINIMAX_H3_M3_GEMM_OBJECT) \
	$(MINIMAX_H3_M3_REAL_GEMM_OBJECT) \
	$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.c \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_COMPILER) \
		$(MINIMAX_H3_M3_GEMM_OBJECT) \
		$(MINIMAX_H3_M3_REAL_GEMM_OBJECT) \
		$(MINIMAX_H3_COMPILER)/minimax_h3_q4_layer.c \
		$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
		-o $@ -framework Foundation -framework Metal -lcurl -lm

$(MINIMAX_H3_M3_E2E_OBJECT): $(MINIMAX_H3_M3)/minimax_h3_m3_e2e.m \
	$(MINIMAX_H3_M3)/minimax_h3_m3_e2e.h \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.h \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c $(MINIMAX_H3_GENERIC)/minimax_h3.h \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.h \
	$(QWEN38_M3)/qwen38_tokenizer.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c17 -Wall -Wextra -Wpedantic -fobjc-arc \
		-DMINIMAX_H3_TOKENIZER_PROFILE -I$(MINIMAX_H3_COMPILER) \
		-I$(QWEN38_M3) -I$(MINIMAX_H3_M3) -I$(MINIMAX_H3_GENERIC) \
		-c $< -o $@

$(MINIMAX_H3_M3_E2E_CLI_OBJECT): \
	$(MINIMAX_H3_M3)/minimax_h3_m3_e2e_cli.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_e2e.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(MINIMAX_H3_M3) -c $< -o $@

$(MINIMAX_H3_M3_E2E): $(MINIMAX_H3_M3_E2E_OBJECT) \
	$(MINIMAX_H3_M3_E2E_CLI_OBJECT) $(MINIMAX_H3_TOKENIZER_OBJECT) \
	$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
	$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
	$(MINIMAX_H3_GENERIC)/minimax_h3.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMINIMAX_H3_TOKENIZER_PROFILE \
		-DMINIMAX_H3_LOCAL_ONLY \
		-I$(MINIMAX_H3_COMPILER) -I$(QWEN38_M3) \
		-I$(MINIMAX_H3_M3) -I$(MINIMAX_H3_GENERIC) \
		$(MINIMAX_H3_M3_E2E_OBJECT) $(MINIMAX_H3_M3_E2E_CLI_OBJECT) \
		$(MINIMAX_H3_TOKENIZER_OBJECT) \
		$(MINIMAX_H3_COMPILER)/minimax_h3_remote_safetensors.c \
		$(MINIMAX_H3_M3)/minimax_h3_m3_tree.c \
		$(MINIMAX_H3_GENERIC)/minimax_h3.c \
		-o $@ -framework Foundation -framework Metal \
		-framework MetalPerformanceShaders -framework ImageIO \
		-framework CoreGraphics -framework CoreFoundation -licucore -lm


$(QWEN38_M3_AIR): $(QWEN38_M3)/qwen38_q4.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_DELTANET_AIR): $(QWEN38_M3)/qwen38_deltanet.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_LAYER_AIR): $(QWEN38_M3)/qwen38_layer.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_ATTENTION_AIR): $(QWEN38_M3)/qwen38_attention.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_GLOBAL_AIR): $(QWEN38_M3)/qwen38_global.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_PREFILL_AIR): $(QWEN38_M3)/qwen38_prefill.metal
	mkdir -p $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(QWEN38_M3_METALLIB): $(QWEN38_M3_AIR) $(QWEN38_M3_DELTANET_AIR) \
	$(QWEN38_M3_LAYER_AIR) $(QWEN38_M3_ATTENTION_AIR) \
	$(QWEN38_M3_GLOBAL_AIR) $(QWEN38_M3_PREFILL_AIR)
	xcrun -sdk macosx metallib $^ -o $@

$(QWEN38_M3_RUNTIME_OBJECT): $(QWEN38_M3)/qwen38_m3.m $(QWEN38_M3)/qwen38_m3.h \
	$(QWEN38_M3)/qwen38_m3_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_BENCH_OBJECT): $(QWEN38_M3)/benchmarks/qwen38_m3_mlp_bench.c $(QWEN38_M3)/qwen38_m3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_BENCH): $(QWEN38_M3_RUNTIME_OBJECT) $(QWEN38_M3_BENCH_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal -lm

$(QWEN38_M3_DELTANET_OBJECT): $(QWEN38_M3)/qwen38_m3_deltanet.m \
	$(QWEN38_M3)/qwen38_m3.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_DELTANET_BENCH_OBJECT): $(QWEN38_M3)/benchmarks/qwen38_m3_deltanet_bench.c \
	$(QWEN38_M3)/qwen38_m3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_DELTANET_BENCH): $(QWEN38_M3_DELTANET_OBJECT) \
	$(QWEN38_M3_DELTANET_BENCH_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal -lm

$(QWEN38_M3_LAYER_OBJECT): $(QWEN38_M3)/qwen38_m3_layer.m \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_LAYER_BENCH_OBJECT): $(QWEN38_M3)/benchmarks/qwen38_m3_layer_bench.c \
	$(QWEN38_M3)/qwen38_m3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_LAYER_BENCH): $(QWEN38_M3_LAYER_OBJECT) \
	$(QWEN38_M3_LAYER_BENCH_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal -lm

$(QWEN38_M3_ATTENTION_OBJECT): $(QWEN38_M3)/qwen38_m3_attention.m \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_attention_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_ATTENTION_BENCH_OBJECT): $(QWEN38_M3)/benchmarks/qwen38_m3_attention_bench.c \
	$(QWEN38_M3)/qwen38_m3.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_ATTENTION_BENCH): $(QWEN38_M3_ATTENTION_OBJECT) \
	$(QWEN38_M3_ATTENTION_BENCH_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal -lm

$(QWEN38_M3_DECODE_OBJECT): $(QWEN38_M3)/qwen38_m3_decode.m \
	$(QWEN38_M3)/qwen38_m3_decode.h $(QWEN38_M3)/qwen38_m3.h \
	$(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_attention_image.h \
	$(QWEN38_M3)/qwen38_m3_global_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 -Wall -Wextra -Wpedantic -fobjc-arc \
		-I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_DECODE_CLI_OBJECT): $(QWEN38_M3)/validation/qwen38_m3_decode.c \
	$(QWEN38_M3)/qwen38_m3_decode.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_DECODE): $(QWEN38_M3_DECODE_OBJECT) \
	$(QWEN38_M3_DECODE_CLI_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal -lm

$(QWEN38_TOKENIZER_OBJECT): $(QWEN38_M3)/qwen38_tokenizer.c \
	$(QWEN38_M3)/qwen38_tokenizer.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_TOKENIZER_CLI_OBJECT): $(QWEN38_M3)/validation/qwen38_tokenizer.c \
	$(QWEN38_M3)/qwen38_tokenizer.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_TOKENIZER_CLI): $(QWEN38_TOKENIZER_OBJECT) \
	$(QWEN38_TOKENIZER_CLI_OBJECT)
	$(CC) $^ -o $@ -framework CoreFoundation -licucore

$(QWEN38_SAMPLER_OBJECT): $(QWEN38_M3)/qwen38_sampler.c \
	$(QWEN38_M3)/qwen38_sampler.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_SAMPLER_TEST): tests/qwen38_sampler_test.c \
	$(QWEN38_M3)/qwen38_sampler.c $(QWEN38_M3)/qwen38_sampler.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) \
		tests/qwen38_sampler_test.c $(QWEN38_M3)/qwen38_sampler.c \
		-o $@ -lm

$(QWEN38_M3_GENERATE_OBJECT): $(QWEN38_M3)/commands/qwen38_m3_generate.c \
	$(QWEN38_M3)/qwen38_m3_decode.h $(QWEN38_M3)/qwen38_tokenizer.h \
	$(QWEN38_M3)/qwen38_sampler.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_GENERATE): $(QWEN38_M3_DECODE_OBJECT) \
	$(QWEN38_TOKENIZER_OBJECT) $(QWEN38_SAMPLER_OBJECT) \
	$(QWEN38_M3_GENERATE_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal \
		-framework CoreFoundation -licucore -lm

$(QWEN38_M3_CHAT_OBJECT): $(QWEN38_M3)/commands/qwen38_m3_chat.c \
	$(QWEN38_M3)/qwen38_m3_decode.h $(QWEN38_M3)/qwen38_tokenizer.h \
	$(QWEN38_M3)/qwen38_sampler.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) -c $< -o $@

$(QWEN38_M3_CHAT): $(QWEN38_M3_DECODE_OBJECT) \
	$(QWEN38_TOKENIZER_OBJECT) $(QWEN38_SAMPLER_OBJECT) \
	$(QWEN38_M3_CHAT_OBJECT)
	$(CC) $^ -o $@ -framework Foundation -framework Metal \
		-framework CoreFoundation -licucore -lm

$(QWEN38_M3_API_STATE_TEST): tests/qwen38_m3_api_state_test.c \
	$(QWEN38_M3_DECODE_OBJECT) $(QWEN38_M3)/qwen38_m3_decode.h \
	$(QWEN38_M3)/qwen38_m3_global_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) \
		tests/qwen38_m3_api_state_test.c $(QWEN38_M3_DECODE_OBJECT) \
		-o $@ -framework Foundation -framework Metal -lm

$(QWEN38_M3_PREFILL_PARITY_TEST): tests/qwen38_m3_prefill_parity_test.c \
	$(QWEN38_M3_DECODE_OBJECT) $(QWEN38_M3)/qwen38_m3_decode.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) \
		tests/qwen38_m3_prefill_parity_test.c \
		$(QWEN38_M3_DECODE_OBJECT) \
		-o $@ -framework Foundation -framework Metal -lm

$(QWEN38_SAFETENSORS_INSPECT): $(QWEN38_COMPILER)/qwen38_safetensors_inspect.c \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) $(QWEN38_COMPILER)/qwen38_safetensors_inspect.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@

$(QWEN38_SAFETENSORS_TEST): tests/qwen38_safetensors_test.c \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) tests/qwen38_safetensors_test.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@

$(QWEN38_SHA256_TEST): tests/qwen38_sha256_test.c \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) tests/qwen38_sha256_test.c \
		$(QWEN38_IMPORT)/qwen38_sha256.c -o $@

$(QWEN38_M3_PACK): $(QWEN38_COMPILER)/qwen38_m3_pack.c \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_m3_pack.c $(QWEN38_IMPORT)/qwen38_sha256.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@ -lm

$(QWEN38_MTP_PACK): $(QWEN38_COMPILER)/qwen38_mtp_pack.c \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_attention_image.h \
	$(QWEN38_M3)/qwen38_m3_mtp_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_mtp_pack.c \
		$(QWEN38_IMPORT)/qwen38_sha256.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@ -lm

$(QWEN38_M3_ATTENTION_PACK): $(QWEN38_COMPILER)/qwen38_m3_attention_pack.c \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_attention_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_m3_attention_pack.c $(QWEN38_IMPORT)/qwen38_sha256.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@

$(QWEN38_M3_GLOBAL_PACK): $(QWEN38_COMPILER)/qwen38_m3_global_pack.c \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h \
	$(QWEN38_IMPORT)/qwen38_safetensors.c $(QWEN38_IMPORT)/qwen38_safetensors.h \
	$(QWEN38_M3)/qwen38_m3.h $(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_global_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_m3_global_pack.c $(QWEN38_IMPORT)/qwen38_sha256.c \
		$(QWEN38_IMPORT)/qwen38_safetensors.c -o $@

$(QWEN38_M3_OMLX_EXPORT): $(QWEN38_M3)/validation/qwen38_m3_export_omlx.c \
	$(QWEN38_M3)/qwen38_m3_image.h \
	$(QWEN38_M3)/qwen38_m3_attention_image.h \
	$(QWEN38_M3)/qwen38_m3_global_image.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_M3) $< -o $@

$(QWEN38_TOKENIZER_PACK): $(QWEN38_COMPILER)/qwen38_tokenizer_pack.c \
	$(QWEN38_M3)/qwen38_tokenizer.h \
	$(QWEN38_IMPORT)/qwen38_sha256.c $(QWEN38_IMPORT)/qwen38_sha256.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(QWEN38_IMPORT) -I$(QWEN38_M3) \
		$(QWEN38_COMPILER)/qwen38_tokenizer_pack.c $(QWEN38_IMPORT)/qwen38_sha256.c \
		-o $@

# ---- Speech: Whisper large-v3-turbo, Qwen3-ASR-1.7B and Community-1 diarization (Metal 4)
# The Metal shaders are embedded as source and compiled at run time, so these
# targets need only the command line tools, not the offline Metal compiler.

WHISPER_TURBO_HEADERS := $(wildcard $(WHISPER_TURBO_GENERIC)/*.h) \
	$(wildcard $(WHISPER_TURBO_SERVER)/*.h)
DIARIZATION_HEADERS := $(wildcard $(DIARIZATION_GENERIC)/*.h)
SPEECH_HEADERS := $(WHISPER_TURBO_HEADERS) $(DIARIZATION_HEADERS) \
	$(QWEN3_ASR_GENERIC)/qwen3_asr.h
DIARIZATION_OBJECTS := $(addprefix $(SPEECH_BUILD)/diarization-, \
	checkpoint.o cluster.o audio.o pipeline.o)
WHISPER_TURBO_CORE_OBJECTS := $(SPEECH_BUILD)/whisper-turbo-image.o \
	$(SPEECH_BUILD)/whisper-turbo-frontend.o \
	$(SPEECH_BUILD)/whisper-turbo-encoder.o
WHISPER_TURBO_SERVER_OBJECTS := $(addprefix $(SPEECH_BUILD)/whisper-turbo-server-, \
	main.o api.o http.o response.o reference.o inference.o search.o \
	diarized.o alignment.o)
WHISPER_TURBO_METAL_OBJECT := $(SPEECH_BUILD)/whisper-turbo-metal.o
SPEECH_ENGINE_OBJECTS := $(WHISPER_TURBO_CORE_OBJECTS) $(DIARIZATION_OBJECTS) \
	$(WHISPER_TURBO_METAL_OBJECT)

$(SPEECH_BUILD):
	mkdir -p $@

$(SPEECH_BUILD)/whisper_turbo_kernels_src.h: \
	$(WHISPER_TURBO_M6)/whisper_turbo_kernels.metal | $(SPEECH_BUILD)
	cd $(WHISPER_TURBO_M6) && xxd -i whisper_turbo_kernels.metal > $(CURDIR)/$@

$(SPEECH_BUILD)/qwen3_kernels_src.h: \
	$(QWEN3_ASR_M6)/qwen3_kernels.metal | $(SPEECH_BUILD)
	cd $(QWEN3_ASR_M6) && xxd -i qwen3_kernels.metal > $(CURDIR)/$@

# The encoder and decoder run in the Metal backend. The portable encoder is
# compiled only for the helpers it shares, with its entry points renamed.
$(SPEECH_BUILD)/whisper-turbo-image.o: $(WHISPER_TURBO_GENERIC)/whisper_turbo_image.c \
	$(SPEECH_HEADERS) | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) $(SPEECH_CFLAGS) $(SPEECH_INCLUDES) \
		-Dcllm_whisper_turbo_encode_mel=cpu_unused_encode_mel \
		-Dcllm_whisper_turbo_encode_mel_cancel=cpu_unused_encode_mel_cancel \
		-c $< -o $@

$(SPEECH_BUILD)/whisper-turbo-%.o: $(WHISPER_TURBO_GENERIC)/whisper_turbo_%.c \
	$(SPEECH_HEADERS) | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) $(SPEECH_CFLAGS) $(SPEECH_INCLUDES) -c $< -o $@

$(SPEECH_BUILD)/whisper-turbo-server-%.o: $(WHISPER_TURBO_SERVER)/%.c \
	$(SPEECH_HEADERS) | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) $(SPEECH_CFLAGS) $(SPEECH_INCLUDES) -c $< -o $@

$(SPEECH_BUILD)/diarization-%.o: $(DIARIZATION_GENERIC)/%.c \
	$(DIARIZATION_HEADERS) | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) $(SPEECH_CFLAGS) $(SPEECH_INCLUDES) -c $< -o $@

$(WHISPER_TURBO_METAL_OBJECT): $(WHISPER_TURBO_M6)/whisper_turbo_metal.m \
	$(SPEECH_BUILD)/whisper_turbo_kernels_src.h $(SPEECH_HEADERS)
	$(CC) $(CPPFLAGS) -O2 -fobjc-arc $(SPEECH_INCLUDES) -c $< -o $@

$(SPEECH_BUILD)/qwen3-asr-metal.o: $(QWEN3_ASR_M6)/qwen3_asr_metal.m \
	$(SPEECH_BUILD)/qwen3_kernels_src.h $(SPEECH_HEADERS)
	$(CC) $(CPPFLAGS) -O2 -fobjc-arc $(SPEECH_INCLUDES) -c $< -o $@

$(SPEECH_BUILD)/qwen3-asr-tokenizer.o: $(QWEN3_ASR_GENERIC)/tokenizer.c \
	$(QWEN3_ASR_GENERIC)/qwen3_asr.h | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) $(SPEECH_CFLAGS) $(SPEECH_INCLUDES) -c $< -o $@

$(SPEECH_BUILD)/qwen3-asr-server.o: $(QWEN3_ASR_GENERIC)/server.c \
	$(SPEECH_HEADERS) | $(SPEECH_BUILD)
	$(CC) $(CPPFLAGS) -O2 -std=gnu11 $(SPEECH_INCLUDES) -c $< -o $@

$(WHISPER_TURBO_SERVER_METAL): $(WHISPER_TURBO_SERVER_OBJECTS) \
	$(SPEECH_ENGINE_OBJECTS)
	$(CC) $^ -o $@ $(LDFLAGS) $(SPEECH_FRAMEWORKS)

$(QWEN3_ASR_SERVER_METAL): $(SPEECH_BUILD)/qwen3-asr-server.o \
	$(SPEECH_BUILD)/qwen3-asr-tokenizer.o $(SPEECH_BUILD)/qwen3-asr-metal.o \
	$(SPEECH_ENGINE_OBJECTS)
	$(CC) $^ -o $@ $(LDFLAGS) $(SPEECH_FRAMEWORKS)

$(DIARIZE_COMMUNITY_METAL): $(SPEECH_BUILD)/diarization-main.o \
	$(SPEECH_ENGINE_OBJECTS)
	$(CC) $^ -o $@ $(LDFLAGS) $(SPEECH_FRAMEWORKS)

$(WHISPER_TURBO_IMPORT_GGML): $(WHISPER_TURBO_COMPILER)/whisper_turbo_import_ggml.c \
	$(WHISPER_TURBO_GENERIC)/whisper_turbo_image.c \
	$(WHISPER_TURBO_GENERIC)/whisper_turbo_encoder.c \
	$(WHISPER_TURBO_GENERIC)/whisper_turbo_frontend.c $(WHISPER_TURBO_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_GENERIC) $(filter %.c,$^) \
		-o $@ $(LDFLAGS) -lm

$(DIARIZATION_INSPECT): $(DIARIZATION_COMPILER)/diarization_inspect.c \
	$(DIARIZATION_GENERIC)/checkpoint.c $(DIARIZATION_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(DIARIZATION_GENERIC) $(filter %.c,$^) \
		-o $@ $(LDFLAGS) -lz

$(WHISPER_TURBO_ALIGNMENT_TEST): tests/whisper_turbo_alignment_test.c \
	$(WHISPER_TURBO_SERVER)/alignment.c $(WHISPER_TURBO_SERVER)/api.c \
	$(WHISPER_TURBO_SERVER)/response.c $(SPEECH_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_SERVER) -I$(DIARIZATION_GENERIC) \
		$(filter %.c,$^) -o $@ $(LDFLAGS) -lm

$(WHISPER_TURBO_SEARCH_TEST): tests/whisper_turbo_search_test.c \
	$(WHISPER_TURBO_SERVER)/search.c $(WHISPER_TURBO_SERVER)/search.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_SERVER) $(filter %.c,$^) \
		-o $@ $(LDFLAGS) -lm

$(WHISPER_TURBO_HTTP_TEST): tests/whisper_turbo_http_test.c \
	$(WHISPER_TURBO_SERVER)/api.c $(WHISPER_TURBO_SERVER)/http.c \
	$(WHISPER_TURBO_SERVER)/response.c $(WHISPER_TURBO_SERVER)/reference.c \
	$(SPEECH_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_SERVER) -I$(DIARIZATION_GENERIC) \
		$(filter %.c,$^) -o $@ $(LDFLAGS) -pthread -lm

$(WHISPER_TURBO_HTTP_MODEL_TEST): tests/whisper_turbo_http_model_test.c \
	$(WHISPER_TURBO_SERVER)/api.c $(SPEECH_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_SERVER) -I$(DIARIZATION_GENERIC) \
		$(filter %.c,$^) -o $@ $(LDFLAGS)

$(WHISPER_TURBO_DIARIZED_API_TEST): tests/whisper_turbo_diarized_api_test.c \
	$(WHISPER_TURBO_SERVER)/api.c $(WHISPER_TURBO_SERVER)/response.c \
	$(WHISPER_TURBO_SERVER)/reference.c $(SPEECH_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(WHISPER_TURBO_SERVER) -I$(DIARIZATION_GENERIC) \
		$(filter %.c,$^) -o $@ $(LDFLAGS) -lm

$(DIARIZATION_PIPELINE_TEST): tests/diarization_pipeline_test.c \
	$(DIARIZATION_GENERIC)/pipeline.c $(DIARIZATION_HEADERS)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(DIARIZATION_GENERIC) $(filter %.c,$^) \
		-o $@ $(LDFLAGS) -lm

clean:
	rm -f \
		$(QWEN38_M3_AIR) \
		$(QWEN38_M3_DELTANET_AIR) $(QWEN38_M3_METALLIB) \
		$(QWEN38_M3_LAYER_AIR) \
		$(QWEN38_M3_ATTENTION_AIR) \
		$(QWEN38_M3_GLOBAL_AIR) \
		$(QWEN38_M3_RUNTIME_OBJECT) $(QWEN38_M3_BENCH_OBJECT) $(QWEN38_M3_BENCH) \
		$(QWEN38_M3_DELTANET_OBJECT) $(QWEN38_M3_DELTANET_BENCH_OBJECT) \
		$(QWEN38_M3_DELTANET_BENCH) $(QWEN38_M3_LAYER_OBJECT) \
		$(QWEN38_M3_LAYER_BENCH_OBJECT) $(QWEN38_M3_LAYER_BENCH)
	rm -f $(QWEN38_M3_ATTENTION_OBJECT) $(QWEN38_M3_ATTENTION_BENCH_OBJECT) \
		$(QWEN38_M3_ATTENTION_BENCH)
	rm -f $(QWEN38_M3_DECODE_OBJECT) $(QWEN38_M3_DECODE_CLI_OBJECT) \
		$(QWEN38_M3_DECODE) $(QWEN38_M3_GENERATE_OBJECT) \
		$(QWEN38_M3_GENERATE)
	rm -f $(QWEN38_SAFETENSORS_INSPECT) $(QWEN38_SAFETENSORS_TEST) \
		$(QWEN38_SHA256_TEST) $(QWEN38_M3_PACK) \
		$(QWEN38_M3_ATTENTION_PACK) $(QWEN38_M3_GLOBAL_PACK) \
		$(QWEN38_M3_OMLX_EXPORT) \
		$(QWEN38_TOKENIZER_PACK) $(QWEN38_TOKENIZER_OBJECT) \
		$(QWEN38_TOKENIZER_CLI_OBJECT) $(QWEN38_TOKENIZER_CLI) \
		$(QWEN38_SAMPLER_OBJECT) $(QWEN38_SAMPLER_TEST)
	rm -f $(MINIMAX_H3_TEST) $(MINIMAX_H3_M3_AOT_TEST) \
		$(MINIMAX_H3_M3_TREE_TEST) $(MINIMAX_H3_M3_CACHE_TEST) \
		$(MINIMAX_H3_M3_SPARSE_TEST) $(MINIMAX_H3_M3_SELECTOR_TEST) \
		$(MINIMAX_H3_M3_ATTENTION_AIR) \
		$(MINIMAX_H3_M3_ATTENTION_METALLIB) \
		$(MINIMAX_H3_M3_ATTENTION_OBJECT) \
		$(MINIMAX_H3_M3_ATTENTION_BENCH_OBJECT) \
		$(MINIMAX_H3_M3_ATTENTION_BENCH) \
		$(MINIMAX_H3_M3_GEMM_OBJECT) $(MINIMAX_H3_M3_GEMM_BENCH_OBJECT) \
		$(MINIMAX_H3_M3_GEMM_BENCH) \
		$(MINIMAX_H3_M3_Q8_GEMM_BENCH_OBJECT) \
		$(MINIMAX_H3_M3_Q8_GEMM_BENCH) $(MINIMAX_H3_M3_REAL_GEMM_OBJECT) \
		$(MINIMAX_H3_M3_REAL_GEMM) $(MINIMAX_H3_M3_E2E_OBJECT) \
		$(MINIMAX_H3_M3_E2E_CLI_OBJECT) $(MINIMAX_H3_M3_E2E) \
		$(MINIMAX_H3_REMOTE_INSPECT) $(MINIMAX_H3_Q4_LAYER_INSPECT) \
		$(MINIMAX_H3_TOKENIZER_PACK) $(MINIMAX_H3_TOKENIZER_OBJECT) \
		$(MINIMAX_H3_TOKENIZER_CLI_OBJECT) $(MINIMAX_H3_TOKENIZER_CLI) \
		$(MINIMAX_H3_TOKENIZER_IMAGE)
	rm -rf $(SPEECH_BUILD)
	rm -f $(WHISPER_TURBO_SERVER_METAL) $(QWEN3_ASR_SERVER_METAL) \
		$(DIARIZE_COMMUNITY_METAL) $(WHISPER_TURBO_IMPORT_GGML) \
		$(DIARIZATION_INSPECT) $(SPEECH_TESTS) \
		$(WHISPER_TURBO_HTTP_MODEL_TEST)
