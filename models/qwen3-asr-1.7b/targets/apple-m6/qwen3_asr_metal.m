/*
 * Qwen3-ASR-1.7B on Apple silicon (Metal 4), no Python: the q3_* interface of qwen3_asr.h, kernels in
 * qwen3_kernels.metal. Written from the model's definition (Qwen3ASRForConditionalGeneration; checked against
 * mlx-audio's qwen3_asr.py and its tensors), reading the MLX 8-bit checkpoint as stored:
 *
 *   audio tower (bf16 -> fp16 on load): 3 x Conv2d(3x3, stride 2, GELU) over [mel 128 x 100 frames] chunks, conv_out
 *     7680 -> 1024, sinusoidal positions restarting every chunk (13 tokens a second), 24 pre-LN transformer layers
 *     with block-diagonal attention over windows of 104 tokens (8 s), ln_post, proj1 + GELU, proj2 -> 2048.
 *   decoder: Qwen3 1.7B -- 28 layers, RMSNorm, GQA 16/8 heads of 128 with q/k RMSNorm and RoPE (theta 1e6; the
 *     multimodal RoPE reduces to plain RoPE when every position is a text position, as it is here), SwiGLU 6144,
 *     tied 8-bit embedding as the LM head. Weights: uint8 affine, group 64 (w = q * scale + bias).
 *
 * GEMMs (audio tower, prompt prefill with the 8-bit weights dequantised to fp16 once per batch) run on the neural
 * accelerators through matmul2d; decoding uses an 8-bit matrix-vector kernel that reads each weight row once for
 * every turn of the batch. All buffers are shared.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "qwen3_asr.h"
#include "whisper_turbo_frontend.h"
#include "qwen3_kernels_src.h"   /* xxd -i qwen3_kernels.metal */

enum { MELS = 128, CHUNK = 100, CHUNK_TOK = 13, WIN_TOK = 104, ED = 1024, EH = 16, EFF = 4096, EL = 24, CH = 480,
       D = 2048, L = 28, QH = 16, KVH = 8, HD = 128, FF = 6144, VOCAB = 151936, OUT_D = 2048,
       MAXB = 8, MAXSEQ = 1024 };   /* MAXB: turns decoded together (16 was slower on the M5 Max, 2026-12-04) */
static const int PRE[] = {151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669};
static const int POST[] = {151670, 151645, 198, 151644, 77091, 198};
#define NPRE 9
#define NPOST 6

typedef id<MTLBuffer> Buf;
typedef struct { Buf q, s, z; int rows, cols; } QLin;
typedef struct { Buf w, b; int rows, cols; } HLin;
typedef struct { HLin q, k, v, o, fc1, fc2; Buf ln1w, ln1b, ln2w, ln2b; } ELayer;
typedef struct { QLin q, k, v, o, gate, up, down; Buf in_norm, post_norm, qn, kn; } DLayer;

struct q3_model {
    float mel_filters[MELS * 201];
    HLin c1, c2, c3, conv_out, proj1, proj2; Buf lnpw, lnpb, pos;
    ELayer el[EL];
    QLin embed; DLayer dl[L]; Buf norm;
    Buf rope_cos, rope_sin, kv, wscratch;
};

static id<MTLDevice> DEV;
static id<MTLCommandQueue> QUEUE;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *PSO;

static int metal_init(void)
{
    if (DEV) return 0;
    @autoreleasepool {
        DEV = MTLCreateSystemDefaultDevice();
        if (!DEV) { fprintf(stderr, "[qwen3-metal] no device\n"); return -1; }
        QUEUE = [DEV newCommandQueue];
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        NSString *src = [[NSString alloc] initWithBytes:qwen3_kernels_metal length:qwen3_kernels_metal_len encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [DEV newLibraryWithSource:src options:o error:&err];
        if (!lib) { fprintf(stderr, "[qwen3-metal] compile: %s\n", err.localizedDescription.UTF8String); DEV = nil; return -1; }
        PSO = [NSMutableDictionary new];
        for (NSString *name in lib.functionNames) {
            id<MTLComputePipelineState> p = [DEV newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!p) { fprintf(stderr, "[qwen3-metal] pipeline %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); DEV = nil; return -1; }
            PSO[name] = p;
        }
    }
    return 0;
}
static Buf buffer(size_t bytes) { return [DEV newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared]; }
static Buf buffer_with(const void *p, size_t bytes) { return [DEV newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared]; }

typedef struct { __unsafe_unretained Buf b; size_t off; } bv;
static bv B(Buf b) { bv r = {b, 0}; return r; }
static bv BO(Buf b, size_t bytes) { bv r = {b, bytes}; return r; }

typedef struct { id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; } enc;
static void begin(enc *x) { x->cb = [QUEUE commandBuffer]; x->e = [x->cb computeCommandEncoder]; }
static int finish(enc *x)
{
    [x->e endEncoding]; [x->cb commit]; [x->cb waitUntilCompleted];
    if (x->cb.error) { fprintf(stderr, "[qwen3-metal] %s\n", x->cb.error.localizedDescription.UTF8String); return -1; }
    x->cb = nil; x->e = nil;
    return 0;
}
static void use(enc *x, NSString *n) { [x->e setComputePipelineState:PSO[n]]; }
static void arg(enc *x, bv v, int i) { [x->e setBuffer:v.b offset:v.off atIndex:i]; }
static void val(enc *x, const void *p, size_t n, int i) { [x->e setBytes:p length:n atIndex:i]; }
static void grid1(enc *x, NSString *n, size_t count)
{
    [x->e dispatchThreads:MTLSizeMake(count ? count : 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, PSO[n].maxTotalThreadsPerThreadgroup), 1, 1)];
}
static void groups(enc *x, size_t gx, size_t gy, size_t threads)
{
    [x->e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

/* ---------------------------------------------------------------- kernels from the host */
static void gemm(enc *x, bv a, bv b, bv c, int m, int n, int k)
{
    int g[4] = {m, n, k, 0};
    /* The matmul2d tile: 64x32 on 4 simdgroups where the GPU has neural accelerators (M5 Max, M6); on an M1 the
       small 32x16 tile on one simdgroup is ~22 % faster (5.3 -> 6.5 TFLOPS on the prefill shapes, M1 Max 2026-12-05).
       Q3_GEMM_TILE=TMxTNsSG picks any tile compiled in qwen3_kernels.metal. Same result either way. */
    static NSString *kn; static int tm = 64, tn = 32, sg = 4;
    if (!kn) {
        const char *e = getenv("Q3_GEMM_TILE"); int a_, b_, c_;
        kn = @"gemm_nt";
        if (!e && [DEV.name hasPrefix:@"Apple M1"]) e = "32x16s1";
        if (e && sscanf(e, "%dx%ds%d", &a_, &b_, &c_) == 3) {
            NSString *cand = [NSString stringWithFormat:@"gemm_nt_%dx%ds%d", a_, b_, c_];
            if (PSO[cand]) { kn = cand; tm = a_; tn = b_; sg = c_; }
            else fprintf(stderr, "[qwen3-metal] Q3_GEMM_TILE=%s: no such kernel, using 64x32s4\n", e);
        }
    }
    use(x, kn); arg(x, a, 0); arg(x, b, 1); arg(x, c, 2); val(x, g, sizeof g, 3);
    groups(x, (n + tn - 1) / tn, (m + tm - 1) / tm, PSO[kn].threadExecutionWidth * sg);
}
static void bias_act(enc *x, bv y, Buf bias, bv res, bv yh, uint32_t n, uint32_t cols, uint32_t act, int has_res, int want_h)
{
    uint32_t p[4] = {n, cols, act, (uint32_t)has_res}, flags = (bias ? 1 : 0) | (want_h ? 2 : 0);
    use(x, @"bias_act"); arg(x, y, 0); arg(x, bias ? B(bias) : y, 1); arg(x, has_res ? res : y, 2); arg(x, want_h ? yh : y, 3);
    val(x, p, 16, 4); val(x, &flags, 4, 5); grid1(x, @"bias_act", n);
}
static void norm(enc *x, bv in, Buf w, Buf b, bv yh, bv yf, uint32_t rows, uint32_t width, float eps, int want_h, int want_f)
{
    uint32_t flags = (b ? 1 : 0) | (want_h ? 2 : 0) | (want_f ? 4 : 0);
    use(x, @"norm"); arg(x, in, 0); arg(x, B(w), 1); arg(x, b ? B(b) : B(w), 2); arg(x, want_h ? yh : in, 3); arg(x, want_f ? yf : in, 4);
    val(x, &width, 4, 5); val(x, &eps, 4, 6); val(x, &flags, 4, 7); groups(x, rows, 1, 256);
}
static void f2h(enc *x, bv in, bv out, uint32_t n) { use(x, @"f2h"); arg(x, in, 0); arg(x, out, 1); val(x, &n, 4, 2); grid1(x, @"f2h", n); }
static void add(enc *x, bv a, bv b, uint32_t n) { use(x, @"add"); arg(x, a, 0); arg(x, b, 1); val(x, &n, 4, 2); grid1(x, @"add", n); }

/* ---------------------------------------------------------------- safetensors */
typedef struct { char name[160]; char dtype[8]; long shape[4]; int nd; size_t off, end; } STensor;
typedef struct { unsigned char *map; size_t size, base; STensor *t; int n; } SFile;

static int sf_open(const char *path, SFile *f)
{
    int fd = open(path, O_RDONLY); struct stat sb;
    if (fd < 0 || fstat(fd, &sb)) { fprintf(stderr, "[qwen3] cannot open %s\n", path); return -1; }
    f->size = sb.st_size; f->map = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (f->map == MAP_FAILED) return -1;
    uint64_t hl; memcpy(&hl, f->map, 8); f->base = 8 + hl;
    const char *h = (const char *)f->map + 8, *e = h + hl, *p = h + 1;
    f->t = calloc(2048, sizeof(STensor)); f->n = 0;
    while (p < e && f->n < 2048) {
        while (p < e && *p != '"') ++p;
        if (p >= e) break;
        const char *ks = ++p; while (*p != '"') ++p;
        STensor *t = &f->t[f->n]; size_t kl = p - ks; ++p;
        int meta = kl == 12 && !memcmp(ks, "__metadata__", 12);
        while (*p != '{') ++p;
        const char *obj = p; int depth = 0;
        for (; p < e; ++p) { if (*p == '{') ++depth; else if (*p == '}' && --depth == 0) break; }
        if (meta || kl >= sizeof t->name) { ++p; continue; }
        memcpy(t->name, ks, kl); t->name[kl] = 0;
        const char *d = strchr(strstr(obj, "\"dtype\"") + 7, '"') + 1; size_t dl = strchr(d, '"') - d;
        memcpy(t->dtype, d, dl < 7 ? dl : 7);
        const char *s = strchr(strstr(obj, "\"shape\""), '[') + 1;
        while (*s != ']') { while (*s == ' ' || *s == ',') ++s; if (*s == ']') break; t->shape[t->nd++] = strtol(s, (char **)&s, 10); }
        const char *o = strchr(strstr(obj, "\"data_offsets\""), '[') + 1;
        t->off = strtoull(o, (char **)&o, 10); while (*o == ' ' || *o == ',') ++o; t->end = strtoull(o, NULL, 10);
        ++f->n; ++p;
    }
    return 0;
}
static const STensor *sf_get(const SFile *f, const char *name)
{
    for (int i = 0; i < f->n; ++i) if (!strcmp(f->t[i].name, name)) return &f->t[i];
    fprintf(stderr, "[qwen3] missing tensor %s\n", name);
    return NULL;
}
static size_t numel(const STensor *t) { size_t n = 1; for (int i = 0; i < t->nd; ++i) n *= t->shape[i]; return n; }
static float bf2f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; memcpy(&f, &w, 4); return f; }
static Buf raw_buf(const SFile *f, const STensor *t) { return buffer_with(f->map + f->base + t->off, t->end - t->off); }
static Buf half_buf(const SFile *f, const char *name, int pad_to)   /* bf16 -> fp16; rows padded to pad_to columns */
{
    const STensor *t = sf_get(f, name); if (!t || strcmp(t->dtype, "BF16")) return nil;
    size_t n = numel(t), rows = t->shape[0], cols = n / rows, pc = pad_to > (int)cols ? (size_t)pad_to : cols;
    Buf b = buffer(rows * pc * 2); _Float16 *o = b.contents; const uint16_t *in = (const uint16_t *)(f->map + f->base + t->off);
    for (size_t r = 0; r < rows; ++r) for (size_t c = 0; c < pc; ++c) o[r * pc + c] = c < cols ? (_Float16)bf2f(in[r * cols + c]) : (_Float16)0;
    return b;
}
static Buf float_buf(const SFile *f, const char *name)
{
    const STensor *t = sf_get(f, name); if (!t || strcmp(t->dtype, "BF16")) return nil;
    size_t n = numel(t); Buf b = buffer(n * 4); float *o = b.contents; const uint16_t *in = (const uint16_t *)(f->map + f->base + t->off);
    for (size_t i = 0; i < n; ++i) o[i] = bf2f(in[i]);
    return b;
}
static int load_hlin(const SFile *f, const char *prefix, int bias, HLin *h)
{
    char n[200]; snprintf(n, sizeof n, "%s.weight", prefix);
    const STensor *t = sf_get(f, n); if (!t) return -1;
    h->rows = (int)t->shape[0]; h->cols = (int)(numel(t) / t->shape[0]);
    if (!(h->w = half_buf(f, n, 0))) return -1;
    h->b = nil;
    if (bias) { snprintf(n, sizeof n, "%s.bias", prefix); if (!(h->b = float_buf(f, n))) return -1; }
    return 0;
}
static int load_qlin(const SFile *f, const char *prefix, QLin *q)
{
    char n[200];
    snprintf(n, sizeof n, "%s.weight", prefix); const STensor *w = sf_get(f, n); if (!w || strcmp(w->dtype, "U32")) return -1;
    q->rows = (int)w->shape[0]; q->cols = (int)w->shape[1] * 4; q->q = raw_buf(f, w);
    snprintf(n, sizeof n, "%s.scales", prefix); const STensor *s = sf_get(f, n);
    snprintf(n, sizeof n, "%s.biases", prefix); const STensor *z = sf_get(f, n);
    if (!s || !z) return -1;
    q->s = raw_buf(f, s); q->z = raw_buf(f, z);
    return 0;
}
static void mel_filters(float *f)
{
    double hz[130], fft[201];
    #define HZ2MEL(x) ((x) < 1000.0 ? 3.0 * (x) / 200.0 : 15.0 + log((x) / 1000.0) / (log(6.4) / 27.0))
    #define MEL2HZ(x) ((x) < 15.0 ? 200.0 * (x) / 3.0 : 1000.0 * exp((log(6.4) / 27.0) * ((x) - 15.0)))
    double lo = HZ2MEL(0.0), hi = HZ2MEL(8000.0);
    for (int i = 0; i < 130; ++i) hz[i] = MEL2HZ(lo + (hi - lo) * i / 129.0);
    for (int i = 0; i < 201; ++i) fft[i] = 8000.0 * i / 200.0;
    for (int m = 0; m < 128; ++m) {
        double enorm = 2.0 / (hz[m + 2] - hz[m]);
        for (int k = 0; k < 201; ++k) {
            double down = (fft[k] - hz[m]) / (hz[m + 1] - hz[m]), up = (hz[m + 2] - fft[k]) / (hz[m + 2] - hz[m + 1]);
            f[m * 201 + k] = (float)(fmax(0.0, fmin(down, up)) * enorm);
        }
    }
}

q3_model *q3_load(const char *dir)
{
    if (metal_init()) return NULL;
    char path[1024]; snprintf(path, sizeof path, "%s/model.safetensors", dir);
    SFile f; if (sf_open(path, &f)) return NULL;
    q3_model *m = calloc(1, sizeof *m);
    mel_filters(m->mel_filters);
    char n[200];
    /* conv weights [out][kh][kw][in] = the GEMM rows of the NHWC im2col; conv1's 9 columns padded to 16 */
    m->c1.w = half_buf(&f, "audio_tower.conv2d1.weight", 16); m->c1.b = float_buf(&f, "audio_tower.conv2d1.bias");
    m->c2.w = half_buf(&f, "audio_tower.conv2d2.weight", 0); m->c2.b = float_buf(&f, "audio_tower.conv2d2.bias");
    m->c3.w = half_buf(&f, "audio_tower.conv2d3.weight", 0); m->c3.b = float_buf(&f, "audio_tower.conv2d3.bias");
    if (!m->c1.w || !m->c2.w || !m->c3.w || load_hlin(&f, "audio_tower.conv_out", 0, &m->conv_out) ||
        load_hlin(&f, "audio_tower.proj1", 1, &m->proj1) || load_hlin(&f, "audio_tower.proj2", 1, &m->proj2) ||
        !(m->lnpw = float_buf(&f, "audio_tower.ln_post.weight")) || !(m->lnpb = float_buf(&f, "audio_tower.ln_post.bias")))
        return NULL;
    for (int i = 0; i < EL; ++i) {
        ELayer *e = &m->el[i];
        #define EP(s) (snprintf(n, sizeof n, "audio_tower.layers.%d." s, i), n)
        if (load_hlin(&f, EP("self_attn.q_proj"), 1, &e->q) || load_hlin(&f, EP("self_attn.k_proj"), 1, &e->k) ||
            load_hlin(&f, EP("self_attn.v_proj"), 1, &e->v) || load_hlin(&f, EP("self_attn.out_proj"), 1, &e->o) ||
            load_hlin(&f, EP("fc1"), 1, &e->fc1) || load_hlin(&f, EP("fc2"), 1, &e->fc2) ||
            !(e->ln1w = float_buf(&f, EP("self_attn_layer_norm.weight"))) || !(e->ln1b = float_buf(&f, EP("self_attn_layer_norm.bias"))) ||
            !(e->ln2w = float_buf(&f, EP("final_layer_norm.weight"))) || !(e->ln2b = float_buf(&f, EP("final_layer_norm.bias"))))
            return NULL;
    }
    if (load_qlin(&f, "model.embed_tokens", &m->embed) || !(m->norm = float_buf(&f, "model.norm.weight"))) return NULL;
    for (int i = 0; i < L; ++i) {
        DLayer *d = &m->dl[i];
        #define DP(s) (snprintf(n, sizeof n, "model.layers.%d." s, i), n)
        if (load_qlin(&f, DP("self_attn.q_proj"), &d->q) || load_qlin(&f, DP("self_attn.k_proj"), &d->k) ||
            load_qlin(&f, DP("self_attn.v_proj"), &d->v) || load_qlin(&f, DP("self_attn.o_proj"), &d->o) ||
            load_qlin(&f, DP("mlp.gate_proj"), &d->gate) || load_qlin(&f, DP("mlp.up_proj"), &d->up) ||
            load_qlin(&f, DP("mlp.down_proj"), &d->down) ||
            !(d->in_norm = float_buf(&f, DP("input_layernorm.weight"))) || !(d->post_norm = float_buf(&f, DP("post_attention_layernorm.weight"))) ||
            !(d->qn = float_buf(&f, DP("self_attn.q_norm.weight"))) || !(d->kn = float_buf(&f, DP("self_attn.k_norm.weight"))))
            return NULL;
    }
    munmap(f.map, f.size); free(f.t);
    m->pos = buffer((size_t)CHUNK_TOK * ED * 4); float *pos = m->pos.contents;
    for (int t = 0; t < CHUNK_TOK; ++t) for (int i = 0; i < ED / 2; ++i) {
        double inv = exp(-log(10000.0) / (ED / 2 - 1) * i);
        pos[t * ED + i] = (float)sin(t * inv); pos[t * ED + ED / 2 + i] = (float)cos(t * inv);
    }
    m->rope_cos = buffer((size_t)MAXSEQ * 64 * 4); m->rope_sin = buffer((size_t)MAXSEQ * 64 * 4);
    float *cs = m->rope_cos.contents, *sn = m->rope_sin.contents;
    for (int p = 0; p < MAXSEQ; ++p) for (int i = 0; i < 64; ++i) {
        double th = p * pow(1000000.0, -2.0 * i / HD);
        cs[p * 64 + i] = (float)cos(th); sn[p * 64 + i] = (float)sin(th);
    }
    m->kv = buffer((size_t)MAXB * L * 2 * KVH * MAXSEQ * HD * 2);
    m->wscratch = buffer((size_t)FF * D * 2);
    return m;
}
void q3_free(q3_model *m) { free(m); }

/* ---------------------------------------------------------------- audio encoder */
static float *host_mel(q3_model *m, const float *audio, size_t samples, size_t *frames)
{
    size_t fr = cllm_whisper_turbo_log_mel_frames(samples), ws = cllm_whisper_turbo_log_mel_workspace_floats(samples);
    float *mel = malloc((size_t)MELS * fr * 4), *work = malloc(ws * 4);
    if (!mel || !work || cllm_whisper_turbo_log_mel(audio, samples, m->mel_filters, mel, work, ws)) { free(mel); free(work); return NULL; }
    free(work); *frames = fr;
    return mel;
}
static int out_len(int n) { int a = (n - 1) / 2 + 1; a = (a - 1) / 2 + 1; return (a - 1) / 2 + 1; }

static Buf encode(q3_model *m, const float *audio, size_t samples, int *count)
{
    size_t frames; float *mel = host_mel(m, audio, samples, &frames);
    if (!mel) return nil;
    int nch = (int)((frames + CHUNK - 1) / CHUNK), ntok = 0;
    Buf din = buffer((size_t)nch * MELS * CHUNK * 4); float *chunks = din.contents; memset(chunks, 0, din.length);
    int *valid = malloc(nch * sizeof(int));
    for (int c = 0; c < nch; ++c) {
        int len = (int)((size_t)(c + 1) * CHUNK <= frames ? CHUNK : frames - (size_t)c * CHUNK);
        for (int b = 0; b < MELS; ++b) for (int t = 0; t < len; ++t)
            chunks[((size_t)c * MELS + b) * CHUNK + t] = mel[(size_t)b * frames + (size_t)c * CHUNK + t];
        valid[c] = out_len(len); ntok += valid[c];
    }
    free(mel);
    Buf src = buffer(ntok * 4), pt = buffer(ntok * 4), lo = buffer(ntok * 4), hi = buffer(ntok * 4);
    int *sr = src.contents, *pp = pt.contents, *l = lo.contents, *h = hi.contents;
    for (int c = 0, r = 0; c < nch; ++c) for (int t = 0; t < valid[c]; ++t, ++r) { sr[r] = c * CHUNK_TOK + t; pp[r] = t; }
    for (int r = 0; r < ntok; ++r) { l[r] = r / WIN_TOK * WIN_TOK; h[r] = l[r] + WIN_TOK < ntok ? l[r] + WIN_TOK : ntok; }
    free(valid);
    const int GB = 8;
    Buf da = buffer((size_t)GB * 64 * 50 * CH * 4), db = buffer((size_t)GB * 32 * 25 * CH * 4);
    Buf cols = buffer((size_t)GB * 32 * 25 * 9 * CH * 2), co = buffer((size_t)nch * CHUNK_TOK * ED * 4);
    enc x; begin(&x);
    for (int c0 = 0; c0 < nch; c0 += GB) {
        int nb = nch - c0 < GB ? nch - c0 : GB;
        struct { bv in; uint32_t H, W, C, kp; HLin *w; Buf y; } st[3] = {
            {BO(din, (size_t)c0 * MELS * CHUNK * 4), MELS, CHUNK, 1, 16, &m->c1, da},
            {B(da), 64, 50, CH, 9 * CH, &m->c2, db}, {B(db), 32, 25, CH, 9 * CH, &m->c3, da}};
        for (int s = 0; s < 3; ++s) {
            uint32_t Ho = (st[s].H - 1) / 2 + 1, Wo = (st[s].W - 1) / 2 + 1, rows = nb * Ho * Wo;
            uint32_t p[4] = {st[s].H, st[s].W, st[s].C, Ho}, q[4] = {Wo, rows, st[s].kp, 0};
            use(&x, @"im2col"); arg(&x, st[s].in, 0); arg(&x, B(cols), 1); val(&x, p, 16, 2); val(&x, q, 16, 3);
            grid1(&x, @"im2col", (size_t)rows * st[s].kp);
            gemm(&x, B(cols), B(st[s].w->w), B(st[s].y), rows, CH, st[s].kp);
            bias_act(&x, B(st[s].y), st[s].w->b, B(st[s].y), B(st[s].y), rows * CH, CH, 1, 0, 0);
        }
        uint32_t total = nb * CHUNK_TOK * CH * 16;
        use(&x, @"flatten"); arg(&x, B(da), 0); arg(&x, B(cols), 1); val(&x, &total, 4, 2); grid1(&x, @"flatten", total);
        gemm(&x, B(cols), B(m->conv_out.w), BO(co, (size_t)c0 * CHUNK_TOK * ED * 4), nb * CHUNK_TOK, ED, CH * 16);
    }
    Buf hs = buffer((size_t)ntok * ED * 4), hh = buffer((size_t)ntok * EFF * 2), y = buffer((size_t)ntok * EFF * 4);
    Buf t1 = buffer((size_t)ntok * ED * 4), t2 = buffer((size_t)ntok * ED * 4), t3 = buffer((size_t)ntok * ED * 4);
    use(&x, @"add_pos"); arg(&x, B(co), 0); arg(&x, B(m->pos), 1); arg(&x, B(src), 2); arg(&x, B(pt), 3); arg(&x, B(hs), 4);
    groups(&x, ntok, 1, 256);
    uint32_t n1 = ntok * ED;
    for (int i = 0; i < EL; ++i) {
        ELayer *e = &m->el[i];
        norm(&x, B(hs), e->ln1w, e->ln1b, B(hh), B(hh), ntok, ED, 1e-5f, 1, 0);
        gemm(&x, B(hh), B(e->q.w), B(t1), ntok, ED, ED); gemm(&x, B(hh), B(e->k.w), B(t2), ntok, ED, ED); gemm(&x, B(hh), B(e->v.w), B(t3), ntok, ED, ED);
        bias_act(&x, B(t1), e->q.b, B(t1), B(t1), n1, ED, 0, 0, 0);
        bias_act(&x, B(t2), e->k.b, B(t2), B(t2), n1, ED, 0, 0, 0);
        bias_act(&x, B(t3), e->v.b, B(t3), B(t3), n1, ED, 0, 0, 0);
        uint32_t p[4] = {ED, ED, ED, ED}, d2[2] = {ED / EH, 1}; float sc = 0.125f;
        use(&x, @"attend"); arg(&x, B(t1), 0); arg(&x, B(t2), 1); arg(&x, B(t3), 2); arg(&x, B(lo), 3); arg(&x, B(hi), 4); arg(&x, B(y), 5);
        val(&x, p, 16, 6); val(&x, d2, 8, 7); val(&x, &sc, 4, 8); groups(&x, ntok, EH, 128);
        f2h(&x, B(y), B(hh), n1);
        gemm(&x, B(hh), B(e->o.w), B(t1), ntok, ED, ED);
        bias_act(&x, B(t1), e->o.b, B(hs), B(t1), n1, ED, 0, 1, 0);
        norm(&x, B(hs), e->ln2w, e->ln2b, B(hh), B(hh), ntok, ED, 1e-5f, 1, 0);
        gemm(&x, B(hh), B(e->fc1.w), B(y), ntok, EFF, ED);
        bias_act(&x, B(y), e->fc1.b, B(y), B(hh), ntok * EFF, EFF, 1, 0, 1);
        gemm(&x, B(hh), B(e->fc2.w), B(t1), ntok, ED, EFF);
        bias_act(&x, B(t1), e->fc2.b, B(hs), B(t1), n1, ED, 0, 1, 0);
    }
    norm(&x, B(hs), m->lnpw, m->lnpb, B(hh), B(hh), ntok, ED, 1e-5f, 1, 0);
    gemm(&x, B(hh), B(m->proj1.w), B(t1), ntok, ED, ED);
    bias_act(&x, B(t1), m->proj1.b, B(t1), B(hh), n1, ED, 1, 0, 1);
    Buf out = buffer((size_t)ntok * OUT_D * 4);
    gemm(&x, B(hh), B(m->proj2.w), B(out), ntok, OUT_D, ED);
    bias_act(&x, B(out), m->proj2.b, B(out), B(out), ntok * OUT_D, OUT_D, 0, 0, 0);
    if (finish(&x)) return nil;
    *count = ntok;
    return out;
}

/* ---------------------------------------------------------------- decoder */
typedef struct { Buf x, q, k, v, att, t, g, u, logits, hh, tok, seq, pos, len, best; int rows; } Work;
static void work_alloc(Work *w, int rows)
{
    w->rows = rows;
    w->x = buffer((size_t)rows * D * 4); w->q = buffer((size_t)rows * D * 4); w->k = buffer((size_t)rows * KVH * HD * 4);
    w->v = buffer((size_t)rows * KVH * HD * 4); w->att = buffer((size_t)rows * D * 4); w->t = buffer((size_t)rows * D * 4);
    w->g = buffer((size_t)rows * FF * 4); w->u = buffer((size_t)rows * FF * 4); w->hh = buffer((size_t)rows * FF * 2);
    w->logits = buffer((size_t)MAXB * VOCAB * 4); w->tok = buffer(rows * 4); w->seq = buffer(rows * 4);
    w->pos = buffer(rows * 4); w->len = buffer(rows * 4); w->best = buffer(MAXB * 4);
}
static void qgemm(enc *x, q3_model *m, const QLin *w, bv a, bv c, int rows)
{
    uint32_t p[2] = {(uint32_t)w->rows, (uint32_t)w->cols};
    use(x, @"dequant"); arg(x, B(w->q), 0); arg(x, B(w->s), 1); arg(x, B(w->z), 2); arg(x, B(m->wscratch), 3); val(x, p, 8, 4);
    grid1(x, @"dequant", (size_t)w->rows * w->cols / 4);
    gemm(x, a, B(m->wscratch), c, rows, w->rows, w->cols);
}
static void qmv(enc *x, const QLin *w, bv in, int nb, bv out)
{
    uint32_t p[4] = {(uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)nb, 0};
    static int rows_per_sg = -1;   /* Q3_QMV_ROWS: 1 (the one-row kernel), 2 (default: best on the M5 Max) or 4 */
    if (rows_per_sg < 0) { const char *e = getenv("Q3_QMV_ROWS"); rows_per_sg = e ? atoi(e) : 2; if (rows_per_sg != 1 && rows_per_sg != 4) rows_per_sg = 2; }
    const int r = nb <= 8 ? rows_per_sg : 1;
    NSString *k = r == 4 ? @"qmv4" : r == 2 ? @"qmv2" : @"qmv";
    use(x, k); arg(x, B(w->q), 0); arg(x, B(w->s), 1); arg(x, B(w->z), 2); arg(x, in, 3); arg(x, out, 4); val(x, p, 16, 5);
    groups(x, (w->rows + 8 * r - 1) / (8 * r), 1, 256);
}
static void decoder_pass(enc *x, q3_model *m, Work *w, int rows, int prefill)
{
    uint32_t nD = rows * D, nF = rows * FF;
    for (uint32_t i = 0; i < L; ++i) {
        DLayer *d = &m->dl[i];
        if (prefill) {
            norm(x, B(w->x), d->in_norm, nil, B(w->hh), B(w->hh), rows, D, 1e-6f, 1, 0);
            qgemm(x, m, &d->q, B(w->hh), B(w->q), rows); qgemm(x, m, &d->k, B(w->hh), B(w->k), rows); qgemm(x, m, &d->v, B(w->hh), B(w->v), rows);
        } else {
            norm(x, B(w->x), d->in_norm, nil, B(w->t), B(w->t), rows, D, 1e-6f, 0, 1);
            qmv(x, &d->q, B(w->t), rows, B(w->q)); qmv(x, &d->k, B(w->t), rows, B(w->k)); qmv(x, &d->v, B(w->t), rows, B(w->v));
        }
        use(x, @"qk_rope_store");
        arg(x, B(w->q), 0); arg(x, B(w->k), 1); arg(x, B(w->v), 2); arg(x, B(d->qn), 3); arg(x, B(d->kn), 4);
        arg(x, B(m->rope_cos), 5); arg(x, B(m->rope_sin), 6); arg(x, B(w->seq), 7); arg(x, B(w->pos), 8); arg(x, B(m->kv), 9);
        val(x, &i, 4, 10); groups(x, rows, QH + KVH, 64);
        float sc = 1.0f / sqrtf((float)HD);
        use(x, @"attend_cache");
        arg(x, B(w->q), 0); arg(x, B(m->kv), 1); arg(x, B(w->seq), 2); arg(x, B(w->len), 3); arg(x, B(w->att), 4);
        val(x, &i, 4, 5); val(x, &sc, 4, 6); groups(x, rows, QH, 128);
        if (prefill) { f2h(x, B(w->att), B(w->hh), nD); qgemm(x, m, &d->o, B(w->hh), B(w->t), rows); }
        else qmv(x, &d->o, B(w->att), rows, B(w->t));
        add(x, B(w->x), B(w->t), nD);
        uint32_t sp[2] = {nF, (uint32_t)prefill};
        if (prefill) {
            norm(x, B(w->x), d->post_norm, nil, B(w->hh), B(w->hh), rows, D, 1e-6f, 1, 0);
            qgemm(x, m, &d->gate, B(w->hh), B(w->g), rows); qgemm(x, m, &d->up, B(w->hh), B(w->u), rows);
            use(x, @"silu_mul"); arg(x, B(w->g), 0); arg(x, B(w->u), 1); arg(x, B(w->hh), 2); val(x, sp, 8, 3); grid1(x, @"silu_mul", nF);
            qgemm(x, m, &d->down, B(w->hh), B(w->t), rows);
        } else {
            norm(x, B(w->x), d->post_norm, nil, B(w->t), B(w->t), rows, D, 1e-6f, 0, 1);
            qmv(x, &d->gate, B(w->t), rows, B(w->g)); qmv(x, &d->up, B(w->t), rows, B(w->u));
            use(x, @"silu_mul"); arg(x, B(w->g), 0); arg(x, B(w->u), 1); arg(x, B(w->hh), 2); val(x, sp, 8, 3); grid1(x, @"silu_mul", nF);
            qmv(x, &d->down, B(w->g), rows, B(w->t));
        }
        add(x, B(w->x), B(w->t), nD);
    }
}
static void lm_head(enc *x, q3_model *m, Work *w, const int *rows_idx, int n)
{
    for (int b = 0; b < n; ++b)
        norm(x, BO(w->x, (size_t)rows_idx[b] * D * 4), m->norm, nil, BO(w->att, (size_t)b * D * 4), BO(w->att, (size_t)b * D * 4), 1, D, 1e-6f, 0, 1);
    qmv(x, &m->embed, B(w->att), n, B(w->logits));
    uint32_t v = VOCAB;
    use(x, @"argmax"); arg(x, B(w->logits), 0); arg(x, B(w->best), 1); val(x, &v, 4, 2); groups(x, n, 1, 256);
}
static double clk(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int run_batch(q3_model *m, int n, const float *const *audio, const size_t *samples, const int *const *force,
                     const int *max_new, int **tokens, int *counts, float *debug_logits)
{
    @autoreleasepool {
    int prof = getenv("Q3_PROFILE") != NULL; double p0 = clk(), p1, p2;
    Buf enc_out[MAXB]; int ntok[MAXB], plen[MAXB], start[MAXB], total = 0, steps = 0;
    for (int b = 0; b < n; ++b) {
        if (!(enc_out[b] = encode(m, audio[b], samples[b], &ntok[b]))) return -1;
        int nf = 0; if (force[b]) while (force[b][nf] >= 0) ++nf;
        plen[b] = NPRE + ntok[b] + NPOST + nf; start[b] = total; total += plen[b];
        if (plen[b] + 8 > MAXSEQ) { fprintf(stderr, "[qwen3] clip too long (%d prompt tokens)\n", plen[b]); return -1; }
    }
    p1 = clk();
    Work w; work_alloc(&w, total < MAXB ? MAXB : total);
    int *tok = w.tok.contents, *seq = w.seq.contents, *pos = w.pos.contents, *len = w.len.contents;
    for (int b = 0; b < n; ++b) {
        int r = start[b], nf = plen[b] - NPRE - ntok[b] - NPOST;
        for (int i = 0; i < NPRE; ++i) tok[r++] = PRE[i];
        for (int i = 0; i < ntok[b]; ++i) tok[r++] = -1;
        for (int i = 0; i < NPOST; ++i) tok[r++] = POST[i];
        for (int i = 0; i < nf; ++i) tok[r++] = force[b][i];
        for (int i = 0; i < plen[b]; ++i) { seq[start[b] + i] = b; pos[start[b] + i] = i; len[start[b] + i] = i + 1; }
        memcpy((float *)w.x.contents + (size_t)(start[b] + NPRE) * D, enc_out[b].contents, (size_t)ntok[b] * D * 4);
    }
    int last[MAXB], next[MAXB], cur[MAXB], done[MAXB], cap[MAXB];
    for (int b = 0; b < n; ++b) {
        last[b] = start[b] + plen[b] - 1; cur[b] = plen[b]; done[b] = 0;
        cap[b] = max_new[b] < MAXSEQ - plen[b] ? max_new[b] : MAXSEQ - plen[b];
        tokens[b] = malloc((cap[b] + 1) * sizeof(int)); counts[b] = 0;
    }
    enc x; begin(&x);
    use(&x, @"embed"); arg(&x, B(m->embed.q), 0); arg(&x, B(m->embed.s), 1); arg(&x, B(m->embed.z), 2); arg(&x, B(w.tok), 3); arg(&x, B(w.x), 4);
    groups(&x, total, 1, 256);
    decoder_pass(&x, m, &w, total, 1);
    lm_head(&x, m, &w, last, n);
    if (finish(&x)) return -1;
    for (int b = 0; b < n; ++b) next[b] = ((int *)w.best.contents)[b];
    p2 = clk();
    if (debug_logits) memcpy(debug_logits, w.logits.contents, VOCAB * 4);
    for (;;) {
        int act[MAXB], na = 0;
        for (int b = 0; b < n; ++b) {
            if (done[b]) continue;
            if (next[b] == Q3_EOS_A || next[b] == Q3_EOS_B || counts[b] >= cap[b]) { done[b] = 1; continue; }
            tokens[b][counts[b]++] = next[b];
            act[na++] = b;
        }
        if (!na) break;
        for (int i = 0; i < na; ++i) { int b = act[i]; tok[i] = next[b]; seq[i] = b; pos[i] = cur[b]; len[i] = cur[b] + 1; }
        int rows_idx[MAXB]; for (int i = 0; i < na; ++i) rows_idx[i] = i;
        begin(&x);
        use(&x, @"embed"); arg(&x, B(m->embed.q), 0); arg(&x, B(m->embed.s), 1); arg(&x, B(m->embed.z), 2); arg(&x, B(w.tok), 3); arg(&x, B(w.x), 4);
        groups(&x, na, 1, 256);
        decoder_pass(&x, m, &w, na, 0);
        lm_head(&x, m, &w, rows_idx, na);
        if (finish(&x)) return -1;
        for (int i = 0; i < na; ++i) { next[act[i]] = ((int *)w.best.contents)[i]; cur[act[i]]++; }
        ++steps;
    }
    if (prof) { double p3 = clk(); fprintf(stderr, "[q3-prof] n=%d rows=%d encode %.0f ms, prefill %.0f ms, decode %d steps %.0f ms (%.1f ms/step)\n",
                                       n, total, 1e3 * (p1 - p0), 1e3 * (p2 - p1), steps, 1e3 * (p3 - p2), steps ? 1e3 * (p3 - p2) / steps : 0); }
    }
    return 0;
}

int q3_transcribe(q3_model *m, int n, const float *const *audio, const size_t *samples, const int *const *force,
                  const int *max_new, int **tokens, int *counts)
{
    for (int i = 0; i < n; i += MAXB) {
        int nb = n - i < MAXB ? n - i : MAXB;
        if (run_batch(m, nb, audio + i, samples + i, force + i, max_new + i, tokens + i, counts + i, NULL)) return -1;
    }
    return 0;
}
float *q3_debug_mel(q3_model *m, const float *audio, size_t samples, size_t *frames) { return host_mel(m, audio, samples, frames); }
float *q3_debug_encoder(q3_model *m, const float *audio, size_t samples, int *tokens)
{
    Buf d = encode(m, audio, samples, tokens); if (!d) return NULL;
    float *h = malloc((size_t)*tokens * OUT_D * 4); memcpy(h, d.contents, (size_t)*tokens * OUT_D * 4);
    return h;
}
float *q3_debug_logits(q3_model *m, const float *audio, size_t samples)
{
    float *l = malloc(VOCAB * 4); int *t, c, mx = 1; const int *f = NULL;
    if (run_batch(m, 1, &audio, &samples, &f, &mx, &t, &c, l)) { free(l); return NULL; }
    free(t);
    return l;
}
void q3_bench(q3_model *m)
{
    if (getenv("Q3_BENCH_GEMM")) {
        /* every matmul2d tile on the engine's GEMM shapes, TFLOPS; Q3_BENCH_GEMM=d: a decode step's shapes (8, 1 and
           4 rows), GB/s of fp16 weights with B walked through 1 GB */
        const int dec0 = getenv("Q3_BENCH_GEMM")[0] == 'd', dec = dec0;
        const int shp[][3] = {{dec ? 8 : 1800, 2048, 2048}, {dec ? 8 : 1800, 6144, 2048}, {dec ? 8 : 1800, 2048, 6144}, {dec ? 1 : 300, dec ? 2048 : 1280, dec ? 2048 : 1280},
                              {dec ? 1 : 300, dec ? 6144 : 5120, dec ? 2048 : 1280}, {dec ? 1 : 300, dec ? 2048 : 1280, dec ? 6144 : 5120}, {dec ? 4 : 2600, dec ? 6144 : 480, dec ? 2048 : 4320}};
        Buf a = buffer((size_t)2600 * 6144 * 2), b = buffer(dec0 ? (size_t)40 * 6144 * 2048 * 2 : (size_t)6144 * 6144 * 2), c = buffer((size_t)2600 * 6144 * 4);
        for (size_t i = 0; i < a.length / 2; ++i) ((uint16_t *)a.contents)[i] = 0x3800 + (i * 7 & 255);
        for (size_t i = 0; i < b.length / 2; ++i) ((uint16_t *)b.contents)[i] = 0x3400 + (i * 13 & 255);
        NSArray *names = [[PSO.allKeys filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"SELF BEGINSWITH 'gemm_nt'"]] sortedArrayUsingSelector:@selector(compare:)];
        for (NSString *kn in names) {
            int tm = 64, tn = 32, sg = 4; sscanf(kn.UTF8String, "gemm_nt_%dx%ds%d", &tm, &tn, &sg);
            fprintf(stderr, "[gemm] %-18s", kn.UTF8String);
            for (int s = 0; s < 7; ++s) {
                int g[4] = {shp[s][0], shp[s][1], shp[s][2], 0}; double best = 1e9;
                for (int rep = 0; rep < 3; ++rep) {
                    enc x; double t0 = clk(); begin(&x);
                    for (int i = 0; i < (dec ? 40 : 4); ++i) {
                        use(&x, kn); arg(&x, B(a), 0); arg(&x, dec ? BO(b, (size_t)i * 6144 * 2048 * 2) : B(b), 1); arg(&x, B(c), 2); val(&x, g, sizeof g, 3);
                        groups(&x, (g[1] + tn - 1) / tn, (g[0] + tm - 1) / tm, PSO[kn].threadExecutionWidth * sg);
                    }
                    finish(&x); double t = (clk() - t0) / (dec ? 40 : 4); if (t < best) best = t;
                }
                if (dec) fprintf(stderr, " %5.0f", 2.0 * g[1] * g[2] / best / 1e9);   /* GB/s of fp16 weights */
                else fprintf(stderr, " %5.2f", 2.0 * g[0] * g[1] * g[2] / best / 1e12);
            }
            fprintf(stderr, "\n");
        }
        return;
    }
    Work w; work_alloc(&w, MAXB);
    for (int nb = 1; nb <= 8; nb *= 8) {
        enc x; double t0 = clk(); begin(&x);
        for (int i = 0; i < 50; ++i) qmv(&x, &m->dl[0].gate, B(w.t), nb, B(w.g));
        finish(&x); double t1 = clk(); begin(&x);
        int *seq = w.seq.contents, *len = w.len.contents, *pos = w.pos.contents;
        for (int b = 0; b < MAXB; ++b) { seq[b] = b; len[b] = 400; pos[b] = 399; }
        for (int i = 0; i < 10; ++i) decoder_pass(&x, m, &w, nb, 0);
        finish(&x); double t2 = clk();
        fprintf(stderr, "[bench] nb=%d gate qmv %.2f ms (%.1f GB/s), decoder pass %.1f ms\n", nb, 1e3 * (t1 - t0) / 50,
                (double)FF * D * 1.06 / ((t1 - t0) / 50) / 1e9, 1e2 * (t2 - t1));
    }
}
