/* Qwen3-ASR-1.7B: the audio encoder and the Qwen3 decoder, reading the MLX 8-bit checkpoint
 * mlx-community/Qwen3-ASR-1.7B-8bit as it is (decoder linears and the tied embedding 8-bit affine, group 64; the
 * audio tower bf16). Greedy decoding, several clips decoded together (their weights are read once per step). */
#ifndef QWEN3_ASR_H
#define QWEN3_ASR_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct q3_model q3_model;

/* dir holds model.safetensors (and vocab.json / tokenizer_config.json for q3_tok_*). NULL on failure. */
q3_model *q3_load(const char *dir);
void q3_free(q3_model *m);

/* Transcribe n clips of 16 kHz mono float audio (each <= 30 s). force[i] is NULL (the model names the language)
 * or a NUL-terminated token-id list ending in -1 placed after "assistant\n" (e.g. "language Spanish<asr_text>").
 * max_new[i] bounds clip i's generated tokens. tokens[i] receives a malloc'd array (caller frees) of the generated
 * ids without the end token; counts[i] its length. 0 on success. */
int q3_transcribe(q3_model *m, int n, const float *const *audio, const size_t *samples, const int *const *force,
                  const int *max_new, int **tokens, int *counts);

/* Debug hooks used by the test mode: the log-mel [128, frames] and the encoder output [tokens, 2048] of one clip,
 * and the logits of the prompt's last position. Each returns a malloc'd float array. */
float *q3_debug_mel(q3_model *m, const float *audio, size_t samples, size_t *frames);
float *q3_debug_encoder(q3_model *m, const float *audio, size_t samples, int *tokens);
float *q3_debug_logits(q3_model *m, const float *audio, size_t samples);
void q3_bench(q3_model *m);

/* Tokenizer (tokenizer.c): byte-level BPE decode only. */
typedef struct q3_tok q3_tok;
q3_tok *q3_tok_load(const char *dir);
void q3_tok_free(q3_tok *t);
/* Splits "language X<asr_text>text" as the model writes it: lang gets X ("" if none or "None"), text the rest,
 * special tokens skipped. Both NUL-terminated, malloc'd. */
void q3_tok_decode(const q3_tok *t, const int *ids, int n, char **lang, char **text);

#define Q3_ASR_TEXT 151704
#define Q3_EOS_A 151643
#define Q3_EOS_B 151645

#ifdef __cplusplus
}
#endif
#endif
