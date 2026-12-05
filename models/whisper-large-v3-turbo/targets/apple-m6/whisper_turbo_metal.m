/*
 * Metal 4 backend for whisper-turbo on Apple silicon: the encoder, decoder and diarization networks behind the
 * same C functions the server calls (cllm_whisper_turbo_encode_mel*, cllm_whisper_turbo_decoder_*, diar_segment,
 * diar_embed, diar_fbank, diar_powerset, diar_dot). Written from the portable C reference.
 *
 * Matrix products run on the GPU's neural accelerators through the Metal 4 tensor op matmul2d (kernels.metal,
 * compiled at run time with MTLLanguageVersion4_0); weights are FP16 in shared buffers, activations FP32. All
 * buffers are shared (unified memory): the decoder's self-attention cache is read and written by the server's beam
 * search with memcpy exactly as on the CPU, because every step waits for its command buffer.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "whisper_turbo_image.h"
#include "whisper_turbo_frontend.h"
#include "network.h"
#include "checkpoint.h"
#include "whisper_turbo_kernels_src.h"   /* xxd -i whisper_turbo_kernels.metal */

enum { WIDTH = 1280, HEADS = 20, MLP = 5120, MELS = 128, ENC_LAYERS = 32, DEC_LAYERS = 4, CONTEXT = 448,
       VOCAB = 51866, MAX_FRAMES = 1500 };

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* ---------------------------------------------------------------- Metal context */

static id<MTLDevice> DEV;
static id<MTLCommandQueue> QUEUE;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *PSO;

static int metal_init(void)
{
    if (DEV) return 0;
    @autoreleasepool {
        DEV = MTLCreateSystemDefaultDevice();
        if (!DEV) { fprintf(stderr, "[metal] no device\n"); return -1; }
        QUEUE = [DEV newCommandQueue];
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        NSString *src = [[NSString alloc] initWithBytes:whisper_turbo_kernels_metal length:whisper_turbo_kernels_metal_len encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [DEV newLibraryWithSource:src options:o error:&err];
        if (!lib) { fprintf(stderr, "[metal] compile: %s\n", err.localizedDescription.UTF8String); DEV = nil; return -1; }
        PSO = [NSMutableDictionary new];
        for (NSString *name in lib.functionNames) {
            id<MTLComputePipelineState> p = [DEV newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!p) { fprintf(stderr, "[metal] pipeline %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); DEV = nil; return -1; }
            PSO[name] = p;
        }
        fprintf(stderr, "[metal] %s, %lu kernels\n", DEV.name.UTF8String, (unsigned long)PSO.count);
    }
    return 0;
}

static id<MTLBuffer> buffer(size_t bytes)
{
    id<MTLBuffer> b = [DEV newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
    if (!b) fprintf(stderr, "[metal] allocation of %zu bytes failed\n", bytes);
    return b;
}

typedef struct { __unsafe_unretained id<MTLBuffer> b; size_t off; } bv;   /* buffer + byte offset */
static bv bvx(id<MTLBuffer> b, size_t off) { bv r = {b, off}; return r; }
static bv fbv(id<MTLBuffer> b, size_t floats) { return bvx(b, floats * 4); }
static bv hbv(id<MTLBuffer> b, size_t halves) { return bvx(b, halves * 2); }

typedef struct { id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; } enc;

static void begin(enc *x) { x->cb = [QUEUE commandBuffer]; x->e = [x->cb computeCommandEncoder]; }

static int finish(enc *x)
{
    [x->e endEncoding];
    [x->cb commit];
    [x->cb waitUntilCompleted];
    if (x->cb.error) { fprintf(stderr, "[metal] %s\n", x->cb.error.localizedDescription.UTF8String); return -1; }
    x->cb = nil; x->e = nil;
    return 0;
}

static void use(enc *x, NSString *name) { [x->e setComputePipelineState:PSO[name]]; }
static void arg(enc *x, bv v, int i) { [x->e setBuffer:v.b offset:v.off atIndex:i]; }
static void val(enc *x, const void *p, size_t n, int i) { [x->e setBytes:p length:n atIndex:i]; }
static void grid1(enc *x, NSString *name, size_t n)
{
    id<MTLComputePipelineState> p = PSO[name];
    NSUInteger tg = MIN((NSUInteger)256, p.maxTotalThreadsPerThreadgroup);
    [x->e dispatchThreads:MTLSizeMake(n ? n : 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
static void groups(enc *x, size_t gx, size_t gy, size_t gz, size_t threads)
{
    [x->e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

typedef struct { int m, n, k, pad; long sa, sb, sc; } gemm_args;

/* C[z][m][n] = A[z][m][k] . B[z][n][k]^T (nt) or A . B[z][k][n] (nn); half in, float out */
static void gemm(enc *x, NSString *kind, bv a, bv b, bv c, int m, int n, int k, int z, long sa, long sb, long sc)
{
    gemm_args g = {m, n, k, 0, sa, sb, sc};
    use(x, kind);
    arg(x, a, 0); arg(x, b, 1); arg(x, c, 2); val(x, &g, sizeof g, 3);
    groups(x, (n + 31) / 32, (m + 63) / 64, z, PSO[kind].threadExecutionWidth * 4);
}

static void f2h(enc *x, bv in, bv out, uint32_t n)
{
    use(x, @"f32_to_half"); arg(x, in, 0); arg(x, out, 1); val(x, &n, 4, 2); grid1(x, @"f32_to_half", n);
}

static void bias_act(enc *x, bv y, bv bias, bv add, uint32_t n, uint32_t cols, uint32_t flags)
{
    uint32_t p[4] = {n, cols, flags, 0};
    use(x, @"bias_act"); arg(x, y, 0); arg(x, bias, 1); arg(x, add, 2); val(x, p, 16, 3); grid1(x, @"bias_act", n);
}

static void layer_norm(enc *x, bv in, bv w, bv b, bv out, uint32_t rows, uint32_t width)
{
    use(x, @"layer_norm"); arg(x, in, 0); arg(x, w, 1); arg(x, b, 2); arg(x, out, 3); val(x, &width, 4, 4);
    groups(x, rows, 1, 1, 256);
}

/* ---------------------------------------------------------------- weights */

typedef struct { id<MTLBuffer> w; size_t rows, cols; } dmat;

static float bf16(const unsigned char *p)
{
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
    float v; memcpy(&v, &bits, 4); return v;
}

static id<MTLBuffer> up_f32(const float *host, size_t n)
{
    if (!host) return nil;
    id<MTLBuffer> b = buffer(n * 4);
    memcpy(b.contents, host, n * 4);
    return b;
}

static int up_mat(const cllm_whisper_turbo_matrix *m, dmat *d)
{
    d->rows = m->rows; d->cols = m->columns;
    d->w = buffer(m->rows * m->columns * 2);
    if (!d->w) return -1;
    __fp16 *out = d->w.contents;
    const size_t cols = m->columns, groups = cols / 128, rb = cllm_whisper_turbo_row_bytes(m);
    dispatch_apply(m->rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        __fp16 *o = out + r * cols;
        if (m->f32) { for (size_t c = 0; c < cols; ++c) o[c] = (__fp16)m->f32[r * cols + c]; return; }
        const unsigned char *row = (m->q8 ? m->q8 : m->q4 ? m->q4 : m->q5) + r * rb;
        for (size_t g = 0; g < groups; ++g) {
            const unsigned char *p = row + g * (m->q8 ? 130 : m->q4 ? 66 : 82);
            const float s = bf16(p);
            for (int j = 0; j < 128; ++j) {
                int v;
                if (m->q8) v = (signed char)p[2 + j];
                else if (m->q4) { v = (j & 1) ? (p[2 + j / 2] >> 4) : (p[2 + j / 2] & 15); v = v >= 8 ? v - 16 : v; }
                else { v = ((j & 1) ? (p[2 + j / 2] >> 4) : (p[2 + j / 2] & 15)) | (((p[66 + (j >> 3)] >> (j & 7)) & 1) << 4);
                       v = v >= 16 ? v - 32 : v; }
                o[g * 128 + j] = (__fp16)(s * (float)v);
            }
        }
    });
    return 0;
}

static int up_conv(const float *w, size_t out, size_t in, dmat *d)
{
    cllm_whisper_turbo_matrix m;
    memset(&m, 0, sizeof m);
    m.f32 = w; m.rows = out; m.columns = in * 3;
    return up_mat(&m, d);
}

typedef struct { id<MTLBuffer> ln1w, ln1b, qb, vb, ob, ln2w, ln2b, fc1b, fc2b; dmat q, k, v, o, fc1, fc2; } denc;
typedef struct { id<MTLBuffer> sln_w, sln_b, sqb, svb, sob, cln_w, cln_b, cqb, cvb, cob, mln_w, mln_b, fc1b, fc2b;
                 dmat sq, sk, sv, so, cq, ck, cv, co, fc1, fc2; } ddec;

static struct {
    const cllm_whisper_turbo_model *source;
    dmat conv1, conv2, embedding;
    id<MTLBuffer> conv1b, conv2b, positions, lnf_w, lnf_b, dec_pos, dec_ln_w, dec_ln_b;
    denc enc[ENC_LAYERS];
    ddec dec[DEC_LAYERS];
    id<MTLBuffer> mel, x, y, norm, q, k, v, ctx, after, hidden, scores, ctxh, xh, bigh, qh, kh, vh, ph;
    id<MTLBuffer> mask, logits, align, best;
} G;

static int device_ready(const cllm_whisper_turbo_model *model)
{
    if (G.source == model) return 0;
    if (G.source != NULL || metal_init()) return -1;
    const double t0 = now_s();
    if (up_conv(model->conv1_weight, WIDTH, MELS, &G.conv1) || up_conv(model->conv2_weight, WIDTH, WIDTH, &G.conv2))
        return -1;
    G.conv1b = up_f32(model->conv1_bias, WIDTH); G.conv2b = up_f32(model->conv2_bias, WIDTH);
    G.positions = up_f32(model->positions, (size_t)MAX_FRAMES * WIDTH);
    G.lnf_w = up_f32(model->final_norm_weight, WIDTH); G.lnf_b = up_f32(model->final_norm_bias, WIDTH);
    for (int l = 0; l < ENC_LAYERS; ++l) {
        const cllm_whisper_turbo_encoder_block_weights *s = &model->layers[l];
        denc *e = &G.enc[l];
        e->ln1w = up_f32(s->attention_norm_weight, WIDTH); e->ln1b = up_f32(s->attention_norm_bias, WIDTH);
        e->qb = up_f32(s->query_bias, WIDTH); e->vb = up_f32(s->value_bias, WIDTH); e->ob = up_f32(s->attention_output_bias, WIDTH);
        e->ln2w = up_f32(s->mlp_norm_weight, WIDTH); e->ln2b = up_f32(s->mlp_norm_bias, WIDTH);
        e->fc1b = up_f32(s->mlp_input_bias, MLP); e->fc2b = up_f32(s->mlp_output_bias, WIDTH);
        if (up_mat(&s->query_weight, &e->q) || up_mat(&s->key_weight, &e->k) || up_mat(&s->value_weight, &e->v) ||
            up_mat(&s->attention_output_weight, &e->o) || up_mat(&s->mlp_input_weight, &e->fc1) ||
            up_mat(&s->mlp_output_weight, &e->fc2))
            return -1;
    }
    const cllm_whisper_turbo_decoder_weights *dw = &model->decoder;
    if (up_mat(&dw->token_embedding, &G.embedding)) return -1;
    G.dec_pos = up_f32(dw->positions, (size_t)CONTEXT * WIDTH);
    G.dec_ln_w = up_f32(dw->final_norm_weight, WIDTH); G.dec_ln_b = up_f32(dw->final_norm_bias, WIDTH);
    for (int l = 0; l < DEC_LAYERS; ++l) {
        const cllm_whisper_turbo_decoder_layer_weights *s = &dw->layers[l];
        ddec *d = &G.dec[l];
        d->sln_w = up_f32(s->self_norm_weight, WIDTH); d->sln_b = up_f32(s->self_norm_bias, WIDTH);
        d->sqb = up_f32(s->self_query_bias, WIDTH); d->svb = up_f32(s->self_value_bias, WIDTH); d->sob = up_f32(s->self_output_bias, WIDTH);
        d->cln_w = up_f32(s->cross_norm_weight, WIDTH); d->cln_b = up_f32(s->cross_norm_bias, WIDTH);
        d->cqb = up_f32(s->cross_query_bias, WIDTH); d->cvb = up_f32(s->cross_value_bias, WIDTH); d->cob = up_f32(s->cross_output_bias, WIDTH);
        d->mln_w = up_f32(s->mlp_norm_weight, WIDTH); d->mln_b = up_f32(s->mlp_norm_bias, WIDTH);
        d->fc1b = up_f32(s->mlp_input_bias, MLP); d->fc2b = up_f32(s->mlp_output_bias, WIDTH);
        if (up_mat(&s->self_query, &d->sq) || up_mat(&s->self_key, &d->sk) || up_mat(&s->self_value, &d->sv) ||
            up_mat(&s->self_output, &d->so) || up_mat(&s->cross_query, &d->cq) || up_mat(&s->cross_key, &d->ck) ||
            up_mat(&s->cross_value, &d->cv) || up_mat(&s->cross_output, &d->co) || up_mat(&s->mlp_input, &d->fc1) ||
            up_mat(&s->mlp_output, &d->fc2))
            return -1;
    }
    const size_t st = (size_t)MAX_FRAMES * WIDTH;
    G.mel = buffer((size_t)MELS * 3000 * 4); G.x = buffer((size_t)3000 * WIDTH * 4); G.y = buffer(st * 4);
    G.norm = buffer(st * 4); G.q = buffer(st * 4); G.k = buffer(st * 4); G.v = buffer(st * 4); G.ctx = buffer(st * 4);
    G.after = buffer(st * 4); G.hidden = buffer((size_t)MAX_FRAMES * MLP * 4); G.ctxh = buffer(st * 4);
    G.scores = buffer((size_t)HEADS * MAX_FRAMES * MAX_FRAMES * 4); G.ph = buffer((size_t)HEADS * MAX_FRAMES * MAX_FRAMES * 2);
    G.xh = buffer((size_t)3000 * MLP * 2); G.bigh = buffer((size_t)MAX_FRAMES * WIDTH * 3 * 2);
    G.qh = buffer(st * 2); G.kh = buffer(st * 2); G.vh = buffer(st * 2);
    G.mask = buffer(VOCAB); G.logits = buffer(VOCAB * 4); G.align = buffer(6 * MAX_FRAMES * 4); G.best = buffer(16);
    G.source = model;
    fprintf(stderr, "[metal] model resident in %.1f s\n", now_s() - t0);
    return 0;
}

/* Y[M][N] = X[M][K] . W^T, then bias / gelu / residual */
static void linear(enc *x, bv in, int M, const dmat *w, id<MTLBuffer> bias, bv out, int gelu, bv add, int has_add)
{
    f2h(x, in, hbv(G.xh, 0), (uint32_t)(M * w->cols));
    gemm(x, @"gemm_nt", hbv(G.xh, 0), hbv(w->w, 0), out, M, (int)w->rows, (int)w->cols, 1, 0, 0, 0);
    uint32_t flags = (bias ? 1 : 0) | (gelu ? 2 : 0) | (has_add ? 4 : 0);
    if (flags) bias_act(x, out, bvx(bias ? bias : G.mask, 0), has_add ? add : bvx(G.mask, 0), (uint32_t)(M * w->rows),
                        (uint32_t)w->rows, flags);
}

/* ---------------------------------------------------------------- encoder */

int cllm_whisper_turbo_encode_mel_cancel(const cllm_whisper_turbo_model *model, const float *mel, size_t input_frames,
                                         size_t layer_count, float *output, cllm_whisper_turbo_encoder_metrics *metrics,
                                         int (*cancel)(void *), void *cancel_context)
{
    if (model == NULL || mel == NULL || output == NULL || metrics == NULL || input_frames == 0 || input_frames > 3000 ||
        layer_count > ENC_LAYERS)
        return -1;
    if (cancel && cancel(cancel_context)) return -1;
    @autoreleasepool {
        if (device_ready(model)) return -1;
        const uint32_t T = (uint32_t)input_frames, F = (uint32_t)cllm_whisper_turbo_stem_output_frames(input_frames);
        if (F > MAX_FRAMES) return -1;
        memset(metrics, 0, sizeof(*metrics));
        metrics->input_frames = input_frames; metrics->output_frames = F; metrics->executed_layers = layer_count;
        double t = now_s();
        memcpy(G.mel.contents, mel, (size_t)MELS * T * 4);
        enc x;
        begin(&x);
        use(&x, @"im2col1"); arg(&x, fbv(G.mel, 0), 0); arg(&x, hbv(G.bigh, 0), 1); val(&x, &T, 4, 2);
        grid1(&x, @"im2col1", (size_t)T * 384);
        gemm(&x, @"gemm_nt", hbv(G.bigh, 0), hbv(G.conv1.w, 0), fbv(G.x, 0), (int)T, WIDTH, 384, 1, 0, 0, 0);
        bias_act(&x, fbv(G.x, 0), fbv(G.conv1b, 0), fbv(G.mask, 0), T * WIDTH, WIDTH, 1 | 2);
        uint32_t tt[2] = {T, F};
        use(&x, @"im2col2"); arg(&x, fbv(G.x, 0), 0); arg(&x, hbv(G.bigh, 0), 1); val(&x, tt, 8, 2);
        grid1(&x, @"im2col2", (size_t)F * 3840);
        gemm(&x, @"gemm_nt", hbv(G.bigh, 0), hbv(G.conv2.w, 0), fbv(G.y, 0), (int)F, WIDTH, 3840, 1, 0, 0, 0);
        bias_act(&x, fbv(G.y, 0), fbv(G.conv2b, 0), fbv(G.positions, 0), F * WIDTH, WIDTH, 1 | 2 | 4);
        if (finish(&x)) return -1;
        metrics->stem_seconds = now_s() - t;
        id<MTLBuffer> state = G.y, next = G.x;
        const uint32_t n = F * WIDTH;
        for (size_t l = 0; l < layer_count; ++l) {
            if (cancel && cancel(cancel_context)) return -1;
            t = now_s();
            const denc *e = &G.enc[l];
            begin(&x);
            layer_norm(&x, fbv(state, 0), fbv(e->ln1w, 0), fbv(e->ln1b, 0), fbv(G.norm, 0), F, WIDTH);
            linear(&x, fbv(G.norm, 0), F, &e->q, e->qb, fbv(G.q, 0), 0, bvx(nil, 0), 0);
            linear(&x, fbv(G.norm, 0), F, &e->k, nil, fbv(G.k, 0), 0, bvx(nil, 0), 0);
            linear(&x, fbv(G.norm, 0), F, &e->v, e->vb, fbv(G.v, 0), 0, bvx(nil, 0), 0);
            id<MTLBuffer> srcs[3] = {G.q, G.k, G.v}, dsts[3] = {G.qh, G.kh, G.vh};
            for (int i = 0; i < 3; ++i) {
                use(&x, @"to_heads"); arg(&x, fbv(srcs[i], 0), 0); arg(&x, hbv(dsts[i], 0), 1); val(&x, &F, 4, 2);
                grid1(&x, @"to_heads", n);
            }
            gemm(&x, @"gemm_nt", hbv(G.qh, 0), hbv(G.kh, 0), fbv(G.scores, 0), (int)F, (int)F, 64, HEADS,
                 (long)F * 64, (long)F * 64, (long)F * F);
            const float scale = 0.125f;
            use(&x, @"softmax_rows"); arg(&x, fbv(G.scores, 0), 0); arg(&x, hbv(G.ph, 0), 1); val(&x, &F, 4, 2); val(&x, &scale, 4, 3);
            groups(&x, (size_t)HEADS * F, 1, 1, 256);
            gemm(&x, @"gemm_nn", hbv(G.ph, 0), hbv(G.vh, 0), fbv(G.ctxh, 0), (int)F, 64, (int)F, HEADS,
                 (long)F * F, (long)F * 64, (long)F * 64);
            use(&x, @"from_heads"); arg(&x, fbv(G.ctxh, 0), 0); arg(&x, fbv(G.ctx, 0), 1); val(&x, &F, 4, 2);
            grid1(&x, @"from_heads", n);
            linear(&x, fbv(G.ctx, 0), F, &e->o, e->ob, fbv(G.after, 0), 0, fbv(state, 0), 1);
            layer_norm(&x, fbv(G.after, 0), fbv(e->ln2w, 0), fbv(e->ln2b, 0), fbv(G.norm, 0), F, WIDTH);
            linear(&x, fbv(G.norm, 0), F, &e->fc1, e->fc1b, fbv(G.hidden, 0), 1, bvx(nil, 0), 0);
            linear(&x, fbv(G.hidden, 0), F, &e->fc2, e->fc2b, fbv(next, 0), 0, fbv(G.after, 0), 1);
            if (finish(&x)) return -1;
            id<MTLBuffer> tmp = state; state = next; next = tmp;
            metrics->layer_seconds[l] = now_s() - t;
        }
        t = now_s();
        if (layer_count == ENC_LAYERS) {
            begin(&x);
            layer_norm(&x, fbv(state, 0), fbv(G.lnf_w, 0), fbv(G.lnf_b, 0), fbv(G.norm, 0), F, WIDTH);
            if (finish(&x)) return -1;
            state = G.norm;
        }
        memcpy(output, state.contents, (size_t)n * 4);
        metrics->final_norm_seconds = now_s() - t;
    }
    return 0;
}

int cllm_whisper_turbo_encode_mel(const cllm_whisper_turbo_model *model, const float *mel, size_t input_frames,
                                  size_t layer_count, float *output, cllm_whisper_turbo_encoder_metrics *metrics)
{
    return cllm_whisper_turbo_encode_mel_cancel(model, mel, input_frames, layer_count, output, metrics, NULL, NULL);
}

/* ---------------------------------------------------------------- decoder */

static const size_t SELF_FLOATS = (size_t)DEC_LAYERS * CONTEXT * WIDTH;

typedef struct {
    id<MTLBuffer> cross_k, cross_v, enc, work, kv;   /* work: h n q c [4*1280] + mlp [5120] */
} dstate;

int cllm_whisper_turbo_decoder_state_init(const cllm_whisper_turbo_decoder_weights *weights, const float *encoder_output,
                                          size_t audio_frames, size_t maximum_tokens,
                                          cllm_whisper_turbo_decoder_state *state,
                                          cllm_whisper_turbo_decoder_metrics *metrics)
{
    if (weights == NULL || encoder_output == NULL || state == NULL || metrics == NULL || audio_frames == 0 ||
        audio_frames > MAX_FRAMES || maximum_tokens == 0 || maximum_tokens > CONTEXT || G.source == NULL ||
        weights != &G.source->decoder)
        return -1;
    memset(state, 0, sizeof(*state));
    memset(metrics, 0, sizeof(*metrics));
    const double t0 = now_s();
    @autoreleasepool {
        dstate *d = calloc(1, sizeof(dstate));
        if (!d) return -1;
        const size_t Fr = audio_frames, cross = (size_t)DEC_LAYERS * Fr * WIDTH;
        d->cross_k = buffer(cross * 4); d->cross_v = buffer(cross * 4); d->enc = buffer(Fr * WIDTH * 4);
        d->work = buffer((size_t)(WIDTH * 4 + MLP) * 4); d->kv = buffer(2 * SELF_FLOATS * 4);
        if (!d->cross_k || !d->cross_v || !d->enc || !d->work || !d->kv) { free(d); return -1; }
        memset(d->kv.contents, 0, 2 * SELF_FLOATS * 4);
        memcpy(d->enc.contents, encoder_output, Fr * WIDTH * 4);
        enc x;
        begin(&x);
        for (int l = 0; l < DEC_LAYERS; ++l) {
            linear(&x, fbv(d->enc, 0), (int)Fr, &G.dec[l].ck, nil, fbv(d->cross_k, (size_t)l * Fr * WIDTH), 0, bvx(nil, 0), 0);
            linear(&x, fbv(d->enc, 0), (int)Fr, &G.dec[l].cv, G.dec[l].cvb, fbv(d->cross_v, (size_t)l * Fr * WIDTH), 0, bvx(nil, 0), 0);
        }
        if (finish(&x)) { free(d); return -1; }
        state->self_key = d->kv.contents;
        state->self_value = (float *)d->kv.contents + SELF_FLOATS;
        state->cross_key = d->cross_k.contents;
        state->cross_value = d->cross_v.contents;
        state->workspace = (float *)(void *)d;
        state->audio_frames = audio_frames;
        state->maximum_tokens = maximum_tokens;
        state->allocated_bytes = (2 * cross + Fr * WIDTH + 2 * SELF_FLOATS) * 4;
    }
    metrics->cross_cache_seconds = now_s() - t0;
    return 0;
}

void cllm_whisper_turbo_decoder_state_free(cllm_whisper_turbo_decoder_state *state)
{
    if (state == NULL) return;
    dstate *d = (dstate *)(void *)state->workspace;
    if (d) {
        d->cross_k = nil; d->cross_v = nil; d->enc = nil; d->work = nil; d->kv = nil;
        free(d);
    }
    memset(state, 0, sizeof(*state));
}

static void gemv(enc *x, bv in, const dmat *w, id<MTLBuffer> bias, bv out, int gelu, bv add, int has_add)
{
    uint32_t p[4] = {(uint32_t)w->rows, (uint32_t)w->cols, (bias ? 1u : 0u) | (gelu ? 2u : 0u) | (has_add ? 4u : 0u), 0};
    use(x, @"gemv"); arg(x, in, 0); arg(x, hbv(w->w, 0), 1); arg(x, out, 2);
    arg(x, bvx(bias ? bias : G.mask, 0), 3); arg(x, has_add ? add : bvx(G.mask, 0), 4); val(x, p, 16, 5);
    groups(x, (w->rows + 7) / 8, 1, 1, 256);
}

static void attend(enc *x, bv q, bv K, bv V, bv out, int frames, int layer, int want)
{
    int p[3] = {frames, layer, want};
    use(x, @"attend_one"); arg(x, q, 0); arg(x, K, 1); arg(x, V, 2); arg(x, out, 3); arg(x, fbv(G.align, 0), 4);
    val(x, p, 12, 5);
    groups(x, HEADS, 1, 1, 128);
}

static int step(const cllm_whisper_turbo_decoder_weights *weights, cllm_whisper_turbo_decoder_state *state,
                uint32_t token, const unsigned char *suppressed, uint32_t *next_token, float *next_logit,
                float *hidden_out, cllm_whisper_turbo_decoder_metrics *metrics)
{
    if (weights == NULL || state == NULL || metrics == NULL || token >= VOCAB || state->workspace == NULL ||
        state->token_count >= state->maximum_tokens || weights != &G.source->decoder)
        return -1;
    dstate *d = (dstate *)(void *)state->workspace;
    const int pos = (int)state->token_count, Fr = (int)state->audio_frames, M = (int)state->maximum_tokens;
    const int want_align = state->alignment != NULL, want_logits = next_token != NULL && next_logit != NULL;
    memset(metrics, 0, sizeof(*metrics));
    metrics->token_position = (size_t)pos;
    const double t = now_s();
    @autoreleasepool {
        id<MTLBuffer> W = d->work;
        bv h = fbv(W, 0), n = fbv(W, WIDTH), q = fbv(W, 2 * WIDTH), c = fbv(W, 3 * WIDTH), mlp = fbv(W, 4 * WIDTH);
        enc x;
        begin(&x);
        uint32_t tp[2] = {token, (uint32_t)pos};
        use(&x, @"embed"); arg(&x, hbv(G.embedding.w, 0), 0); arg(&x, fbv(G.dec_pos, 0), 1); arg(&x, h, 2); val(&x, tp, 8, 3);
        grid1(&x, @"embed", WIDTH);
        for (int l = 0; l < DEC_LAYERS; ++l) {
            const ddec *w = &G.dec[l];
            bv sk = fbv(d->kv, (size_t)l * M * WIDTH), sv = fbv(d->kv, SELF_FLOATS + (size_t)l * M * WIDTH);
            layer_norm(&x, h, fbv(w->sln_w, 0), fbv(w->sln_b, 0), n, 1, WIDTH);
            gemv(&x, n, &w->sq, w->sqb, q, 0, bvx(nil, 0), 0);
            gemv(&x, n, &w->sk, nil, fbv(d->kv, ((size_t)l * M + pos) * WIDTH), 0, bvx(nil, 0), 0);
            gemv(&x, n, &w->sv, w->svb, fbv(d->kv, SELF_FLOATS + ((size_t)l * M + pos) * WIDTH), 0, bvx(nil, 0), 0);
            attend(&x, q, sk, sv, c, pos + 1, -1, 0);
            gemv(&x, c, &w->so, w->sob, h, 0, h, 1);                 /* in place: h += attn (row-local) */
            layer_norm(&x, h, fbv(w->cln_w, 0), fbv(w->cln_b, 0), n, 1, WIDTH);
            gemv(&x, n, &w->cq, w->cqb, q, 0, bvx(nil, 0), 0);
            attend(&x, q, fbv(d->cross_k, (size_t)l * Fr * WIDTH), fbv(d->cross_v, (size_t)l * Fr * WIDTH), c, Fr, l, want_align);
            gemv(&x, c, &w->co, w->cob, h, 0, h, 1);
            layer_norm(&x, h, fbv(w->mln_w, 0), fbv(w->mln_b, 0), n, 1, WIDTH);
            gemv(&x, n, &w->fc1, w->fc1b, mlp, 1, bvx(nil, 0), 0);
            gemv(&x, mlp, &w->fc2, w->fc2b, h, 0, h, 1);
        }
        layer_norm(&x, h, fbv(G.dec_ln_w, 0), fbv(G.dec_ln_b, 0), n, 1, WIDTH);
        if (want_logits) {
            gemv(&x, n, &G.embedding, nil, fbv(G.logits, 0), 0, bvx(nil, 0), 0);
            if (suppressed) memcpy(G.mask.contents, suppressed, VOCAB);
            uint32_t p[2] = {VOCAB, suppressed ? 1u : 0u};
            use(&x, @"mask_argmax"); arg(&x, fbv(G.logits, 0), 0); arg(&x, bvx(G.mask, 0), 1); arg(&x, bvx(G.best, 0), 2);
            val(&x, p, 8, 3);
            groups(&x, 1, 1, 1, 1024);
        }
        if (finish(&x)) return -1;
        const float *hn = (const float *)W.contents + WIDTH;
        if (hidden_out) memcpy(hidden_out, hn, WIDTH * 4);
        if (want_align) {
            const size_t stride = (size_t)M * Fr;
            for (int s = 0; s < 6; ++s)
                memcpy(state->alignment + (size_t)s * stride + (size_t)pos * Fr,
                       (const float *)G.align.contents + (size_t)s * MAX_FRAMES, (size_t)Fr * 4);
        }
        metrics->step_seconds = now_s() - t;
        if (want_logits) {
            const int *best = G.best.contents;
            *next_token = (uint32_t)best[0];
            memcpy(next_logit, &best[1], 4);
            if (state->logits) memcpy(state->logits, G.logits.contents, VOCAB * 4);
        }
    }
    state->token_count += 1;
    return 0;
}

int cllm_whisper_turbo_decoder_step(const cllm_whisper_turbo_decoder_weights *weights,
                                    cllm_whisper_turbo_decoder_state *state, uint32_t token, uint32_t *next_token,
                                    float *next_logit, float *hidden_out, cllm_whisper_turbo_decoder_metrics *metrics)
{
    return step(weights, state, token, NULL, next_token, next_logit, hidden_out, metrics);
}

int cllm_whisper_turbo_decoder_step_filtered(const cllm_whisper_turbo_decoder_weights *weights,
                                             cllm_whisper_turbo_decoder_state *state, uint32_t token,
                                             const unsigned char *suppressed_tokens, uint32_t *next_token,
                                             float *next_logit, float *hidden_out,
                                             cllm_whisper_turbo_decoder_metrics *metrics)
{
    return step(weights, state, token, suppressed_tokens, next_token, next_logit, hidden_out, metrics);
}

int cllm_whisper_turbo_decoder_consume(const cllm_whisper_turbo_decoder_weights *weights,
                                       cllm_whisper_turbo_decoder_state *state, uint32_t token, float *hidden_out,
                                       cllm_whisper_turbo_decoder_metrics *metrics)
{
    return step(weights, state, token, NULL, NULL, NULL, hidden_out, metrics);
}

/* ---------------------------------------------------------------- diarization */

/* Device copies of checkpoint tensors, keyed by tensor name (not by host address: the server maps the checkpoint
   again on every request, and an address-keyed cache would upload the weights again whenever it lands elsewhere). */
static NSMutableDictionary<NSString *, id<MTLBuffer>> *WCACHE;
static struct { id<MTLBuffer> sx, sy, sz, gates, filters, ea, eb, ec, es, cols; } DZ;

static const float *wt(const diar_checkpoint *m, const char *name, int rank, size_t a, size_t b, size_t c, size_t d)
{
    size_t s[] = {a, b, c, d};
    const float *p = diar_weights(m, name, rank, s);
    if (!p) fprintf(stderr, "missing or incompatible tensor: %s\n", name);
    return p;
}

static int diar_ready(void)
{
    if (DZ.sx) return 0;
    if (metal_init()) return -1;
    WCACHE = [NSMutableDictionary new];
    DZ.sx = buffer((size_t)DIAR_SAMPLES * 4); DZ.sy = buffer((size_t)5325 * 80 * 4); DZ.sz = buffer((size_t)DIAR_FRAMES * 256 * 4);
    DZ.gates = buffer((size_t)2 * DIAR_FRAMES * 512 * 4); DZ.filters = buffer((size_t)80 * 251 * 4);
    const size_t act = (size_t)80 * 998 * 32;
    DZ.ea = buffer(act * 4); DZ.eb = buffer(act * 4); DZ.ec = buffer(act * 4); DZ.es = buffer(act * 4);
    DZ.cols = buffer(act * 9 * 2);
    return DZ.cols ? 0 : -1;
}

/* f32 tensor cached by name */
static id<MTLBuffer> cached(const char *key, const float *host, size_t n)
{
    NSString *k = [NSString stringWithUTF8String:key];
    id<MTLBuffer> b = WCACHE[k];
    if (!b && host) { b = up_f32(host, n); WCACHE[k] = b; }
    return b;
}

float diar_dot(const float *a, const float *b, size_t n)
{
    float s = 0;
    for (size_t k = 0; k < n; ++k) s += a[k] * b[k];
    return s;
}

void diar_powerset(const float *p, float *mask, size_t frames)
{
    static const unsigned bits[] = {0, 1, 2, 4, 3, 5, 6};
    for (size_t t = 0; t < frames; ++t) {
        int k = 0;
        for (int j = 1; j < 7; ++j) if (p[t * 7 + j] > p[t * 7 + k]) k = j;
        for (int s = 0; s < 3; ++s) mask[t * 3 + s] = (float)((bits[k] >> s) & 1);
    }
}

static void gemm_f32(enc *x, bv a, bv b, bv c, int m, int n, int k)
{
    gemm_args g = {m, n, k, 0, 0, 0, 0};
    use(x, @"gemm_nt_f32"); arg(x, a, 0); arg(x, b, 1); arg(x, c, 2); val(x, &g, sizeof g, 3);
    groups(x, (n + 31) / 32, (m + 63) / 64, 1, PSO[@"gemm_nt_f32"].threadExecutionWidth * 4);
}

static int dbg_check(const char *what, id<MTLBuffer> b, size_t n)
{
    const float *p = b.contents; size_t bad = 0; double mx = 0;
    for (size_t i = 0; i < n; ++i) { if (!isfinite(p[i])) ++bad; else if (fabs(p[i]) > mx) mx = fabs(p[i]); }
    fprintf(stderr, "[metal-debug] %s: %zu non-finite of %zu, max |x| %g\n", what, bad, n, mx);
    return 0;
}
int diar_segment(const diar_checkpoint *m, const float *audio, float *prob)
{
    @autoreleasepool {
        if (diar_ready()) return -1;
        const float *nw = wt(m, "sincnet.wav_norm1d.weight", 1, 1, 0, 0, 0), *nb = wt(m, "sincnet.wav_norm1d.bias", 1, 1, 0, 0, 0);
        if (!nw || !nb) return -1;
        double mean = 0, var = 0;
        for (int i = 0; i < DIAR_SAMPLES; ++i) mean += audio[i];
        mean /= DIAR_SAMPLES;
        for (int i = 0; i < DIAR_SAMPLES; ++i) { const double z = audio[i] - mean; var += z * z; }
        const float sc = nw[0] / sqrtf((float)(var / DIAR_SAMPLES) + 1e-5f);
        float *x0 = DZ.sx.contents;
        for (int i = 0; i < DIAR_SAMPLES; ++i) x0[i] = (audio[i] - (float)mean) * sc + nb[0];
        const float *low = wt(m, "sincnet.conv1d.0.filterbank.low_hz_", 2, 40, 1, 0, 0),
                    *band = wt(m, "sincnet.conv1d.0.filterbank.band_hz_", 2, 40, 1, 0, 0),
                    *win = wt(m, "sincnet.conv1d.0.filterbank.window_", 1, 125, 0, 0, 0),
                    *nn = wt(m, "sincnet.conv1d.0.filterbank.n_", 2, 1, 125, 0, 0);
        if (!low || !band || !win || !nn) return -1;
        float *filters = DZ.filters.contents;
        for (int c = 0; c < 40; ++c) {
            const float lo = 50 + fabsf(low[c]), hi = fminf(8000, lo + 50 + fabsf(band[c])), bw = hi - lo;
            if (bw <= 0) return -1;
            for (int k = 0; k < 125; ++k) {
                const float a = (sinf(hi * nn[k]) - sinf(lo * nn[k])) / nn[k] * win[k] / bw;
                const float b = (cosf(lo * nn[k]) - cosf(hi * nn[k])) / nn[k] * win[k] / bw;
                filters[c * 251 + k] = filters[c * 251 + 250 - k] = a;
                filters[(c + 40) * 251 + k] = b;
                filters[(c + 40) * 251 + 250 - k] = -b;
            }
            filters[c * 251 + 125] = 1;
            filters[(c + 40) * 251 + 125] = 0;
        }
        enc x;
        begin(&x);
        /* three conv + |.|/max-pool + instance norm + leaky stages: outputs sy, sz, sx */
        id<MTLBuffer> outs[3] = {DZ.sy, DZ.sz, DZ.sx};
        id<MTLBuffer> in = DZ.sx;
        int t = DIAR_SAMPLES, ci = 1;
        for (int layer = 0; layer < 3; ++layer) {
            const int co = layer ? 60 : 80, kernel = layer ? 5 : 251, stride = layer ? 1 : 10;
            const int nt = ((t - kernel) / stride + 1) / 3;
            id<MTLBuffer> w = DZ.filters, b = DZ.filters;
            char name[192], bname[192];
            if (layer) {
                snprintf(name, sizeof name, "sincnet.conv1d.%d.weight", layer);
                snprintf(bname, sizeof bname, "sincnet.conv1d.%d.bias", layer);
                const float *hw = wt(m, name, 3, co, ci, kernel, 0), *hb = wt(m, bname, 1, co, 0, 0, 0);
                if (!hw || !hb) return -1;
                w = cached(name, hw, (size_t)co * ci * kernel); b = cached(bname, hb, co);
            }
            struct { int ci, co, kernel, stride, absolute, nt; } a = {ci, co, kernel, stride, !layer, nt};
            use(&x, @"conv1_pool"); arg(&x, fbv(in, 0), 0); arg(&x, fbv(w, 0), 1); arg(&x, fbv(b, 0), 2); arg(&x, fbv(outs[layer], 0), 3);
            val(&x, &a, sizeof a, 4);
            grid1(&x, @"conv1_pool", (size_t)nt * co);
            snprintf(name, sizeof name, "sincnet.norm1d.%d.weight", layer);
            snprintf(bname, sizeof bname, "sincnet.norm1d.%d.bias", layer);
            const float *g = wt(m, name, 1, co, 0, 0, 0), *be = wt(m, bname, 1, co, 0, 0, 0);
            if (!g || !be) return -1;
            uint32_t tc[2] = {(uint32_t)nt, (uint32_t)co};
            use(&x, @"inst_norm"); arg(&x, fbv(outs[layer], 0), 0); arg(&x, fbv(cached(name, g, co), 0), 1);
            arg(&x, fbv(cached(bname, be, co), 0), 2); val(&x, tc, 8, 3);
            groups(&x, co, 1, 1, 256);
            in = outs[layer]; t = nt; ci = co;
        }
        if (getenv("WT_METAL_DEBUG")) { finish(&x); dbg_check("sincnet out", in, (size_t)t * ci); begin(&x); }
        if (t != DIAR_FRAMES) { fprintf(stderr, "[metal] segmentation frames %d\n", t); return -1; }
        /* in = sx [589][60]; BiLSTM layers write sz, sy, sz, sy */
        id<MTLBuffer> lb[2] = {DZ.sz, DZ.sy};
        id<MTLBuffer> xin = in;
        int which = 0;
        for (int layer = 0; layer < 4; ++layer) {
            id<MTLBuffer> y = lb[which];
            char key[64];
            snprintf(key, sizeof key, "lstm.l%d.whT", layer);
            NSString *kw = [NSString stringWithUTF8String:key];
            snprintf(key, sizeof key, "lstm.l%d.bias", layer);
            NSString *kb = [NSString stringWithUTF8String:key];
            for (int rev = 0; rev < 2; ++rev) {
                char name[192];
                const char *suffix = rev ? "_reverse" : "";
                snprintf(name, sizeof name, "lstm.weight_ih_l%d%s", layer, suffix);
                const float *wi = wt(m, name, 2, 512, ci, 0, 0);
                if (!wi) return -1;
                gemm_f32(&x, fbv(xin, 0), fbv(cached(name, wi, (size_t)512 * ci), 0), fbv(DZ.gates, (size_t)rev * DIAR_FRAMES * 512),
                         DIAR_FRAMES, 512, ci);
            }
            if (!WCACHE[kw]) {
                id<MTLBuffer> whT = buffer((size_t)2 * 128 * 512 * 2), bias = buffer((size_t)2 * 512 * 4);
                __fp16 *o = whT.contents; float *bo = bias.contents;
                for (int rev = 0; rev < 2; ++rev) {
                    char n1[192], n2[192], n3[192];
                    const char *suffix = rev ? "_reverse" : "";
                    snprintf(n1, sizeof n1, "lstm.weight_hh_l%d%s", layer, suffix);
                    snprintf(n2, sizeof n2, "lstm.bias_ih_l%d%s", layer, suffix);
                    snprintf(n3, sizeof n3, "lstm.bias_hh_l%d%s", layer, suffix);
                    const float *wh = wt(m, n1, 2, 512, 128, 0, 0), *bi = wt(m, n2, 1, 512, 0, 0, 0), *bh = wt(m, n3, 1, 512, 0, 0, 0);
                    if (!wh || !bi || !bh) return -1;
                    for (int j = 0; j < 512; ++j) {
                        for (int k = 0; k < 128; ++k) o[(size_t)rev * 128 * 512 + k * 512 + j] = (__fp16)wh[(size_t)j * 128 + k];
                        bo[rev * 512 + j] = bi[j] + bh[j];
                    }
                }
                WCACHE[kw] = whT; WCACHE[kb] = bias;
            }
            if (getenv("WT_METAL_DEBUG")) {
                finish(&x); dbg_check("lstm gates", DZ.gates, (size_t)2 * DIAR_FRAMES * 512);
                const __fp16 *hw = WCACHE[kw].contents; size_t bad = 0; float mx = 0;
                for (size_t i = 0; i < 2 * 128 * 512; ++i) { float v = hw[i]; if (!isfinite(v)) ++bad; else if (fabsf(v) > mx) mx = fabsf(v); }
                fprintf(stderr, "[metal-debug] whT layer %d: %zu non-finite, max %g; bias ok %d\n", layer, bad, mx, isfinite(((float *)WCACHE[kb].contents)[0]));
                begin(&x);
            }
            const uint32_t T = DIAR_FRAMES;
            use(&x, @"lstm2"); arg(&x, fbv(DZ.gates, 0), 0); arg(&x, hbv(WCACHE[kw], 0), 1); arg(&x, fbv(WCACHE[kb], 0), 2);
            arg(&x, fbv(y, 0), 3); val(&x, &T, 4, 4);
            groups(&x, 2, 1, 1, 512);
            if (getenv("WT_METAL_DEBUG")) {
                finish(&x); dbg_check("lstm out", y, (size_t)DIAR_FRAMES * 256);
                const float *yy = y.contents; size_t bf = 0, br = 0; int first = -1;
                for (int tt = 0; tt < DIAR_FRAMES; ++tt) for (int j = 0; j < 256; ++j) if (!isfinite(yy[tt * 256 + j])) { if (j < 128) ++bf; else ++br; if (first < 0) first = tt; }
                fprintf(stderr, "[metal-debug]   forward bad %zu reverse bad %zu first frame %d\n", bf, br, first);
                begin(&x);
            }
            xin = y; which ^= 1; ci = 256;
        }
        const char *names[3] = {"linear.0", "linear.1", "classifier"};
        const int ins[3] = {256, 128, 128}, outsz[3] = {128, 128, 7};
        for (int i = 0; i < 3; ++i) {
            char wn[64], bnm[64];
            snprintf(wn, sizeof wn, "%s.weight", names[i]);
            snprintf(bnm, sizeof bnm, "%s.bias", names[i]);
            const float *hw = wt(m, wn, 2, outsz[i], ins[i], 0, 0), *hb = wt(m, bnm, 1, outsz[i], 0, 0, 0);
            if (!hw || !hb) return -1;
            id<MTLBuffer> y = lb[which];
            gemm_f32(&x, fbv(xin, 0), fbv(cached(wn, hw, (size_t)outsz[i] * ins[i]), 0), fbv(y, 0), DIAR_FRAMES, outsz[i], ins[i]);
            uint32_t p[3] = {(uint32_t)(DIAR_FRAMES * outsz[i]), (uint32_t)outsz[i], i < 2 ? 1u : 0u};
            use(&x, @"bias_leaky"); arg(&x, fbv(y, 0), 0); arg(&x, fbv(cached(bnm, hb, outsz[i]), 0), 1); val(&x, p, 12, 2);
            grid1(&x, @"bias_leaky", (size_t)DIAR_FRAMES * outsz[i]);
            xin = y; which ^= 1;
        }
        if (finish(&x)) return -1;
        memcpy(prob, xin.contents, (size_t)DIAR_FRAMES * 7 * 4);
    }
    for (int i = 0; i < DIAR_FRAMES; ++i) {
        float mx = prob[i * 7], sum = 0;
        for (int j = 1; j < 7; ++j) mx = fmaxf(mx, prob[i * 7 + j]);
        for (int j = 0; j < 7; ++j) { prob[i * 7 + j] = expf(prob[i * 7 + j] - mx); sum += prob[i * 7 + j]; }
        if (!isfinite(sum) || sum <= 0) { fprintf(stderr, "[metal] segmentation frame %d not finite (%g %g %g)\n", i, prob[i*7], prob[i*7+1], prob[i*7+6]); return -1; }
        for (int j = 0; j < 7; ++j) prob[i * 7 + j] /= sum;
    }
    return 0;
}

/* Kaldi-compatible fbank on the CPU: radix-2 FFT with a precomputed twiddle table, frames in parallel. */
static float TW_C[256], TW_S[256];
static unsigned REV[512];
static void fft512(float *re, float *im)
{
    for (unsigned i = 0; i < 512; ++i) {
        const unsigned j = REV[i];
        if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (unsigned len = 2, step = 256; len <= 512; len *= 2, step /= 2)
        for (unsigned start = 0; start < 512; start += len)
            for (unsigned k = 0; k < len / 2; ++k) {
                const float c = TW_C[k * step], s = TW_S[k * step];
                const unsigned a = start + k, b = a + len / 2;
                const float vr = re[b] * c - im[b] * s, vi = re[b] * s + im[b] * c;
                re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi;
            }
}

int diar_fbank(const float *audio, size_t samples, float *out)
{
    if (samples < 400 || samples > DIAR_SAMPLES) return -1;
    const int frames = (int)((samples - 400) / 160 + 1);
    static float mel[80][256], window[400];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const float low = 1127 * logf(1 + 20.f / 700), high = 1127 * logf(1 + 8000.f / 700), delta = (high - low) / 81;
        for (int mm = 0; mm < 80; ++mm)
            for (int k = 0; k < 256; ++k) {
                const float f = 1127 * logf(1 + (k * 16000.f / 512) / 700);
                mel[mm][k] = fmaxf(0, fminf((f - low - mm * delta) / delta, (low + (mm + 2) * delta - f) / delta));
            }
        for (int j = 0; j < 400; ++j) window[j] = 0.54f - 0.46f * cosf(6.283185307179586f * j / 399);
        for (unsigned k = 0; k < 256; ++k) { TW_C[k] = cosf(-6.283185307179586f * k / 512); TW_S[k] = sinf(-6.283185307179586f * k / 512); }
        for (unsigned i = 0; i < 512; ++i) { unsigned r = 0; for (unsigned b = 0; b < 9; ++b) r |= ((i >> b) & 1) << (8 - b); REV[i] = r; }
    });
    dispatch_apply((size_t)frames, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tt) {
        const int t = (int)tt;
        float re[512] = {0}, im[512] = {0}, raw[400];
        double mean = 0;
        for (int j = 0; j < 400; ++j) { raw[j] = audio[t * 160 + j] * 32768; mean += raw[j]; }
        mean /= 400;
        for (int j = 0; j < 400; ++j) raw[j] -= (float)mean;
        for (int j = 0; j < 400; ++j) re[j] = (raw[j] - 0.97f * raw[j ? j - 1 : 0]) * window[j];
        fft512(re, im);
        float power[256];
        for (int k = 0; k < 256; ++k) power[k] = re[k] * re[k] + im[k] * im[k];
        for (int mm = 0; mm < 80; ++mm) out[(size_t)t * 80 + mm] = logf(fmaxf(FLT_EPSILON, diar_dot(mel[mm], power, 256)));
    });
    for (int mm = 0; mm < 80; ++mm) {
        double mean = 0;
        for (int t = 0; t < frames; ++t) mean += out[(size_t)t * 80 + mm];
        mean /= frames;
        for (int t = 0; t < frames; ++t) out[(size_t)t * 80 + mm] -= (float)mean;
    }
    return frames;
}

/* conv (k x k, stride, pad k/2) + folded batch norm (+relu); x [h][t][ci] -> y [oh][ot][co] */
static int conv2(enc *x, const diar_checkpoint *m, const char *base, const char *bnb, id<MTLBuffer> in, int h, int t,
                 int ci, int co, int kernel, int stride, int relu, id<MTLBuffer> out, int *oh, int *ot)
{
    char wn[192], fk[192];
    snprintf(wn, sizeof wn, "%s.weight", base);
    snprintf(fk, sizeof fk, "%s.fold", bnb);
    *oh = (h - 1) / stride + 1;
    *ot = (t - 1) / stride + 1;
    const int K = ci * kernel * kernel;
    const size_t rows = (size_t)(*oh) * (*ot);
    NSString *kwn = [NSString stringWithUTF8String:wn], *kfk = [NSString stringWithUTF8String:fk];
    if (!WCACHE[kwn]) {
        const float *w = wt(m, wn, 4, co, ci, kernel, kernel);
        if (!w) return -1;
        cllm_whisper_turbo_matrix mm;
        memset(&mm, 0, sizeof mm);
        mm.f32 = w; mm.rows = co; mm.columns = K;
        dmat d;
        if (up_mat(&mm, &d)) return -1;              /* [co][ci*k*k] as FP16, the im2col order */
        WCACHE[kwn] = d.w;
    }
    if (!WCACHE[kfk]) {
        char n1[192], n2[192], n3[192], n4[192];
        snprintf(n1, sizeof n1, "%s.weight", bnb); snprintf(n2, sizeof n2, "%s.bias", bnb);
        snprintf(n3, sizeof n3, "%s.running_mean", bnb); snprintf(n4, sizeof n4, "%s.running_var", bnb);
        const float *g = wt(m, n1, 1, co, 0, 0, 0), *be = wt(m, n2, 1, co, 0, 0, 0), *mu = wt(m, n3, 1, co, 0, 0, 0),
                    *va = wt(m, n4, 1, co, 0, 0, 0);
        if (!g || !be || !mu || !va) return -1;
        id<MTLBuffer> f = buffer(512 * 4);
        float *fo = f.contents;
        for (int c = 0; c < co; ++c) { fo[c] = g[c] / sqrtf(va[c] + 1e-5f); fo[256 + c] = be[c] - mu[c] * fo[c]; }
        WCACHE[kfk] = f;
    }
    struct { int h, t, ci, kernel, stride, oh, ot; } a = {h, t, ci, kernel, stride, *oh, *ot};
    use(x, @"im2col2d"); arg(x, fbv(in, 0), 0); arg(x, hbv(DZ.cols, 0), 1); val(x, &a, sizeof a, 2);
    grid1(x, @"im2col2d", rows * K);
    gemm(x, @"gemm_nt", hbv(DZ.cols, 0), hbv(WCACHE[kwn], 0), fbv(out, 0), (int)rows, co, K, 1, 0, 0, 0);
    uint32_t p[3] = {(uint32_t)(rows * co), (uint32_t)co, (uint32_t)relu};
    use(x, @"bn"); arg(x, fbv(out, 0), 0); arg(x, fbv(WCACHE[kfk], 0), 1); val(x, p, 12, 2);
    grid1(x, @"bn", rows * co);
    return 0;
}

int diar_embed(const diar_checkpoint *m, const float *audio, const float *masks, float *emb)
{
    @autoreleasepool {
        if (diar_ready()) return -1;
        static float fbank[998 * 80];
        const int frames = diar_fbank(audio, DIAR_SAMPLES, fbank);
        if (frames != 998) return -1;
        float *xt = DZ.ea.contents;
        for (int f = 0; f < 80; ++f)
            for (int i = 0; i < 998; ++i) xt[(size_t)f * 998 + i] = fbank[(size_t)i * 80 + f];
        int h = 80, t = 998, ci = 1, nh, nt;
        id<MTLBuffer> x = DZ.ea, y = DZ.eb, z = DZ.ec, sc = DZ.es;
        enc e;
        begin(&e);
        if (conv2(&e, m, "resnet.conv1", "resnet.bn1", x, h, t, 1, 32, 3, 1, 1, y, &nh, &nt)) { finish(&e); return -1; }
        { id<MTLBuffer> tmp = x; x = y; y = tmp; }
        ci = 32;
        const int blocks[] = {3, 4, 6, 3};
        for (int stage = 0; stage < 4; ++stage)
            for (int b = 0; b < blocks[stage]; ++b) {
                const int co = 32 << stage, stride = stage && b == 0 ? 2 : 1;
                char base[192], bnb[192];
                int zh, zt;
                snprintf(base, sizeof base, "resnet.layer%d.%d.conv1", stage + 1, b);
                snprintf(bnb, sizeof bnb, "resnet.layer%d.%d.bn1", stage + 1, b);
                if (conv2(&e, m, base, bnb, x, h, t, ci, co, 3, stride, 1, y, &nh, &nt)) { finish(&e); return -1; }
                snprintf(base, sizeof base, "resnet.layer%d.%d.conv2", stage + 1, b);
                snprintf(bnb, sizeof bnb, "resnet.layer%d.%d.bn2", stage + 1, b);
                if (conv2(&e, m, base, bnb, y, nh, nt, co, co, 3, 1, 0, z, &zh, &zt)) { finish(&e); return -1; }
                id<MTLBuffer> skip = x;
                if (stride != 1 || ci != co) {
                    snprintf(base, sizeof base, "resnet.layer%d.%d.shortcut.0", stage + 1, b);
                    snprintf(bnb, sizeof bnb, "resnet.layer%d.%d.shortcut.1", stage + 1, b);
                    if (conv2(&e, m, base, bnb, x, h, t, ci, co, 1, stride, 0, sc, &zh, &zt)) { finish(&e); return -1; }
                    skip = sc;
                }
                const uint32_t n = (uint32_t)((size_t)nh * nt * co);
                use(&e, @"add_relu"); arg(&e, fbv(z, 0), 0); arg(&e, fbv(skip, 0), 1); val(&e, &n, 4, 2);
                grid1(&e, @"add_relu", n);
                { id<MTLBuffer> tmp = x; x = z; z = tmp; }
                h = nh; t = nt; ci = co;
            }
        if (finish(&e)) return -1;
        if (h != 10 || t != 125 || ci != 256) return -1;
        const float *feat = x.contents;
        const float *pw = wt(m, "resnet.seg_1.weight", 2, 256, 5120, 0, 0), *pb = wt(m, "resnet.seg_1.bias", 1, 256, 0, 0, 0);
        if (!pw || !pb) return -1;
        for (int s = 0; s < 3; ++s) {
            float weights[125], stats[5120];
            double v1 = 1e-8, v2 = 0;
            for (int i = 0; i < t; ++i) {
                weights[i] = masks[(size_t)(i * DIAR_FRAMES / t) * 3 + s];
                v1 += weights[i];
                v2 += weights[i] * weights[i];
            }
            if (v1 < 0.5) { for (int j = 0; j < 256; ++j) emb[s * 256 + j] = NAN; continue; }
            for (int c = 0; c < 256; ++c)
                for (int f = 0; f < 10; ++f) {
                    const int d = c * 10 + f;
                    double mean = 0, var = 0;
                    for (int i = 0; i < t; ++i) mean += feat[((size_t)f * t + i) * 256 + c] * weights[i];
                    mean /= v1;
                    for (int i = 0; i < t; ++i) { const double a = feat[((size_t)f * t + i) * 256 + c] - mean; var += a * a * weights[i]; }
                    stats[d] = (float)mean;
                    stats[2560 + d] = (float)sqrt(var / (v1 - v2 / v1 + 1e-8));
                }
            for (int j = 0; j < 256; ++j) {
                emb[s * 256 + j] = diar_dot(stats, pw + (size_t)j * 5120, 5120) + pb[j];
                if (!isfinite(emb[s * 256 + j])) return -1;
            }
        }
    }
    return 0;
}
