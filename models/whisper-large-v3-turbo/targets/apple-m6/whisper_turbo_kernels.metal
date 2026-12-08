// Metal 4 compute kernels for whisper-turbo on Apple silicon (whisper_turbo_metal.m).
// Matrix products use the Metal 4 tensor op matmul2d (MetalPerformancePrimitives), which runs on the GPU's
// neural accelerators; everything else is plain compute. Compiled at run time with MTLLanguageVersion4_0.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { int m, n, k, pad; long sa, sb, sc; };   // per-z element strides of A, B, C

// C[z][m][n] = A[z][m][k] . B[z][n][k]^T  (B in PyTorch [out][in] layout), half in, float out
kernel void gemm_nt(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                    constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> a(A + tg.z * g.sa, dextents<int32_t, 2>(g.k, g.m));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(B + tg.z * g.sb, dextents<int32_t, 2>(g.k, g.n));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C + tg.z * g.sc, dextents<int32_t, 2>(g.n, g.m));
  constexpr auto d = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto ta = a.slice(0, tg.y * 64);
  auto tb = b.slice(0, tg.x * 32);
  auto tc = c.slice(tg.x * 32, tg.y * 64);
  op.run(ta, tb, tc);
}

// gemm_nt with other tile shapes, for the diarization ResNet (chosen by N in conv2: 2026-12-04 on the M5 Max,
// 64x32 reached 8-22 TFLOPS on these shapes, 128x64 33-40)
#define GEMM_NT_TILE(NAME, TM, TN, SG) \
kernel void NAME(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]], \
                 constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) { \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> a(A, dextents<int32_t, 2>(g.k, g.m)); \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(B, dextents<int32_t, 2>(g.k, g.n)); \
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C, dextents<int32_t, 2>(g.n, g.m)); \
  constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false); \
  matmul2d<d, execution_simdgroups<SG>> op; \
  auto ta = a.slice(0, tg.y * TM); auto tb = b.slice(0, tg.x * TN); auto tc = c.slice(tg.x * TN, tg.y * TM); \
  op.run(ta, tb, tc); }
GEMM_NT_TILE(gemm_nt_128x32, 128, 32, 4)
GEMM_NT_TILE(gemm_nt_64x32s2, 64, 32, 2)
GEMM_NT_TILE(gemm_nt_128x64, 128, 64, 4)
// smaller tiles: 32x32 on one simdgroup is the best on an M1 Max (2026-12-05), where the large tiles above lose;
// conv2 picks it there, DIAR_GEMM_TILE=TMxTNsSG picks any
GEMM_NT_TILE(gemm_nt_16x16s1, 16, 16, 1)
GEMM_NT_TILE(gemm_nt_32x16s1, 32, 16, 1)
GEMM_NT_TILE(gemm_nt_32x32s1, 32, 32, 1)
GEMM_NT_TILE(gemm_nt_32x32s4, 32, 32, 4)
GEMM_NT_TILE(gemm_nt_64x16s2, 64, 16, 2)
GEMM_NT_TILE(gemm_nt_64x32s4, 64, 32, 4)

// C[z][m][n] = A[z][m][k] . B[z][k][n]  (both row-major), half in, float out
kernel void gemm_nn(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                    constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> a(A + tg.z * g.sa, dextents<int32_t, 2>(g.k, g.m));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(B + tg.z * g.sb, dextents<int32_t, 2>(g.n, g.k));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C + tg.z * g.sc, dextents<int32_t, 2>(g.n, g.m));
  constexpr auto d = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto ta = a.slice(0, tg.y * 64);
  auto tb = b.slice(tg.x * 32, 0);
  auto tc = c.slice(tg.x * 32, tg.y * 64);
  op.run(ta, tb, tc);
}

// C[m][n] = A[m][k] . B[n][k]^T, float in and out (diarization: LSTM input projections, small linear layers)
kernel void gemm_nt_f32(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *C [[buffer(2)]],
                        constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  tensor<device float, dextents<int32_t, 2>, tensor_inline> a(A, dextents<int32_t, 2>(g.k, g.m));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> b(B, dextents<int32_t, 2>(g.k, g.n));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C, dextents<int32_t, 2>(g.n, g.m));
  constexpr auto d = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto ta = a.slice(0, tg.y * 64);
  auto tb = b.slice(0, tg.x * 32);
  auto tc = c.slice(tg.x * 32, tg.y * 64);
  op.run(ta, tb, tc);
}

kernel void f32_to_half(device const float *in [[buffer(0)]], device half *out [[buffer(1)]],
                        constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = half(in[i]);
}

// erf by Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7); Metal has no erf
inline float erf_as(float x) {
  const float s = x < 0.f ? -1.f : 1.f;
  x = fabs(x);
  const float t = 1.f / (1.f + 0.3275911f * x);
  const float y = 1.f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);
  return s * y;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_as(x * 0.70710678118654752440f)); }

// y[i] = act(y[i] + bias[i % cols]) + add[i]; flags: 1 bias, 2 gelu, 4 add
kernel void bias_act(device float *y [[buffer(0)]], device const float *bias [[buffer(1)]],
                     device const float *add [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  const uint n = p.x, cols = p.y, flags = p.z;
  if (i >= n) return;
  float v = y[i];
  if (flags & 1) v += bias[i % cols];
  if (flags & 2) v = gelu(v);
  if (flags & 4) v += add[i];
  y[i] = v;
}

kernel void copy_f32(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = in[i];
}

// LayerNorm over `width` columns, one threadgroup (256 threads) per row
kernel void layer_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                       device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                       constant uint &width [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                       uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  device const float *r = x + (ulong)row * width;
  device float *o = y + (ulong)row * width;
  float s = 0.f;
  for (uint i = t; i < width; i += 256) s += r[i];
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (uint i = 0; i < 8; ++i) tot += red[i];
  const float mean = tot / width;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.f;
  for (uint i = t; i < width; i += 256) { const float d = r[i] - mean; v += d * d; }
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vt = 0.f;
  for (uint i = 0; i < 8; ++i) vt += red[i];
  const float inv = rsqrt(vt / width + 1e-5f);
  for (uint i = t; i < width; i += 256) o[i] = (r[i] - mean) * inv * w[i] + b[i];
}

// conv1 im2col: mel [128][T] -> cols [T][384], tap order matches [out][in][3]
kernel void im2col1(device const float *mel [[buffer(0)]], device half *cols [[buffer(1)]],
                    constant uint &T [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= T * 384) return;
  const int t = i / 384, r = i % 384, c = r / 3, tap = r % 3, src = t + tap - 1;
  cols[i] = half(src >= 0 && src < int(T) ? mel[(ulong)c * T + src] : 0.f);
}

// conv2 im2col, stride 2: x [T][1280] -> cols [T2][3840]
kernel void im2col2(device const float *x [[buffer(0)]], device half *cols [[buffer(1)]],
                    constant uint2 &tt [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint T = tt.x, T2 = tt.y;
  if (i >= T2 * 3840) return;
  const int t2 = i / 3840, r = i % 3840, c = r / 3, tap = r % 3, src = 2 * t2 + tap - 1;
  cols[i] = half(src >= 0 && src < int(T) ? x[(ulong)src * 1280 + c] : 0.f);
}

// [F][1280] float -> head-major [20][F][64] half (scaled), for the attention GEMMs
kernel void to_heads(device const float *x [[buffer(0)]], device half *y [[buffer(1)]],
                     constant uint &F [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= F * 1280) return;
  const uint f = i / 1280, c = i % 1280, h = c / 64, d = c % 64;
  y[((ulong)h * F + f) * 64 + d] = half(x[i]);
}

// head-major [20][F][64] float -> [F][1280] float
kernel void from_heads(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       constant uint &F [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= F * 1280) return;
  const uint f = i / 1280, c = i % 1280, h = c / 64, d = c % 64;
  y[i] = x[((ulong)h * F + f) * 64 + d];
}

// row softmax of scale * s [rows][n] into half probabilities; one threadgroup (256) per row
kernel void softmax_rows(device const float *s [[buffer(0)]], device half *p [[buffer(1)]],
                         constant uint &n [[buffer(2)]], constant float &scale [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  device const float *r = s + (ulong)row * n;
  device half *o = p + (ulong)row * n;
  float m = -INFINITY;
  for (uint i = t; i < n; i += 256) m = max(m, r[i] * scale);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (uint i = 0; i < 8; ++i) mx = max(mx, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.f;
  for (uint i = t; i < n; i += 256) z += exp(r[i] * scale - mx);
  z = simd_sum(z);
  if (lane == 0) red[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float zt = 0.f;
  for (uint i = 0; i < 8; ++i) zt += red[i];
  const float inv = 1.f / zt;
  for (uint i = t; i < n; i += 256) o[i] = half(exp(r[i] * scale - mx) * inv);
}

// y[n] = act(sum_k x[k] W[n][k] + bias[n]) + add[n] for one input row (decoder); one simdgroup per output row
kernel void gemv(device const float *x [[buffer(0)]], device const half *W [[buffer(1)]], device float *y [[buffer(2)]],
                 device const float *bias [[buffer(3)]], device const float *add [[buffer(4)]],
                 constant uint4 &p [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint rows = p.x, K = p.y, flags = p.z;
  const uint row = tg * 8 + sg;
  if (row >= rows) return;
  device const half *w = W + (ulong)row * K;
  float s = 0.f;
  for (uint k = lane * 4; k < K; k += 128) {
    const half4 wv = *(device const half4 *)(w + k);
    const float4 xv = *(device const float4 *)(x + k);
    s += dot(float4(wv), xv);
  }
  s = simd_sum(s);
  if (lane == 0) {
    if (flags & 1) s += bias[row];
    if (flags & 2) s = gelu(s);
    if (flags & 4) s += add[row];
    y[row] = s;
  }
}

// One query over `frames` keys per head; one threadgroup (128) per head. align gets the raw scaled scores of the
// six alignment heads of layers 2 and 3.
kernel void attend_one(device const float *q [[buffer(0)]], device const float *K [[buffer(1)]],
                       device const float *V [[buffer(2)]], device float *out [[buffer(3)]],
                       device float *align [[buffer(4)]], constant int3 &p [[buffer(5)]],
                       uint h [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sc[1500];
  threadgroup float red[4];
  const int frames = p.x, layer = p.y, want = p.z;
  const uint off = h * 64;
  const int sel = layer == 2 ? (h == 4 ? 0 : h == 11 ? 1 : -1)
                : layer == 3 ? (h == 3 ? 2 : h == 6 ? 3 : h == 11 ? 4 : h == 14 ? 5 : -1) : -1;
  float m = -INFINITY;
  for (int f = t; f < frames; f += 128) {
    device const float *k = K + (ulong)f * 1280 + off;
    float d = 0.f;
    for (int c = 0; c < 64; c += 4) d += dot(*(device const float4 *)(q + off + c), *(device const float4 *)(k + c));
    d *= 0.125f;
    sc[f] = d;
    if (want && sel >= 0) align[sel * 1500 + f] = d;
    m = max(m, d);
  }
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mx = max(max(red[0], red[1]), max(red[2], red[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.f;
  for (int f = t; f < frames; f += 128) { const float e = exp(sc[f] - mx); sc[f] = e; z += e; }
  z = simd_sum(z);
  if (lane == 0) red[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = 1.f / (red[0] + red[1] + red[2] + red[3]);
  if (t < 64) {
    float acc = 0.f;
    for (int f = 0; f < frames; ++f) acc += sc[f] * V[(ulong)f * 1280 + off + t];
    out[off + t] = acc * inv;
  }
}

kernel void embed(device const half *emb [[buffer(0)]], device const float *pos [[buffer(1)]],
                  device float *hidden [[buffer(2)]], constant uint2 &tp [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
  if (i < 1280) hidden[i] = float(emb[(ulong)tp.x * 1280 + i]) + pos[(ulong)tp.y * 1280 + i];
}

// masked argmax with first-index tie breaking; masked logits become -inf. One threadgroup of 1024.
kernel void mask_argmax(device float *logits [[buffer(0)]], device const uchar *mask [[buffer(1)]],
                        device int *best [[buffer(2)]], constant uint2 &p [[buffer(3)]],
                        uint t [[thread_position_in_threadgroup]]) {
  threadgroup float bv[1024];
  threadgroup int bi[1024];
  const uint n = p.x, use_mask = p.y;
  float v = -INFINITY; int idx = 0x7fffffff;
  for (uint i = t; i < n; i += 1024) {
    float l = logits[i];
    if (use_mask && mask[i]) { l = -INFINITY; logits[i] = l; }
    if (l > v || (l == v && int(i) < idx)) { v = l; idx = i; }
  }
  bv[t] = v; bi[t] = idx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 512; s; s >>= 1) {
    if (t < s) {
      const float ov = bv[t + s]; const int oi = bi[t + s];
      if (ov > bv[t] || (ov == bv[t] && oi < bi[t])) { bv[t] = ov; bi[t] = oi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) { best[0] = bi[0]; ((device float *)best)[1] = bv[0]; }
}

// ---------------------------------------------------------------- diarization

inline float leaky(float x) { return x >= 0.f ? x : 0.01f * x; }
inline float sig(float x) { return x >= 0.f ? 1.f / (1.f + exp(-x)) : exp(x) / (1.f + exp(x)); }
// tanh saturates to +-1 in FP32 past |x| = 9; Metal's tanh returns NaN for large |x| (the LSTM cell state grows)
inline float stanh(float x) { return tanh(clamp(x, -15.f, 15.f)); }

struct ConvPoolArgs { int ci, co, ks, st, absolute, nt; long xs, ys; };   // xs, ys: per-window strides

// y[i][o] = max_p act(dot(x[(3i+p)*stride .. +kernel][ci], w[o]) + b[o]), register-blocked: one thread per pooled
// output position computes 8 channels from each input load; the 8 filters are staged in threadgroup memory (at most
// 8 x 80 x 5 or 8 x 251 floats). Each output sums in the CPU's order (bias or 0, then c, then k). Grid (ceil(nt/256), ceil(co/8), windows), 256 threads.
kernel void conv1_pool8(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                        device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                        constant ConvPoolArgs &a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float ws[8 * 400];
  x += tg.z * a.xs; y += tg.z * a.ys;
  const int o0 = tg.y * 8, nc = min(8, a.co - o0), K = a.ci * a.ks;
  for (int e = tid; e < nc * K; e += 256) ws[e] = w[(ulong)o0 * K + e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int i = tg.x * 256 + tid;
  if (i >= a.nt) return;
  float best[8];
  for (int j = 0; j < 8; ++j) best[j] = -INFINITY;
  for (int p = 0; p < 3; ++p) {
    const int base = (i * 3 + p) * a.st;
    float z[8];
    for (int j = 0; j < 8; ++j) z[j] = a.absolute ? 0.f : (j < nc ? b[o0 + j] : 0.f);
    for (int c = 0; c < a.ci; ++c)
      for (int k = 0; k < a.ks; ++k) {
        const float xv = x[(ulong)(base + k) * a.ci + c];
        const int e = c * a.ks + k;
        for (int j = 0; j < 8; ++j) z[j] += xv * ws[j * K + e];
      }
    for (int j = 0; j < 8; ++j) best[j] = max(best[j], a.absolute ? fabs(z[j]) : z[j]);
  }
  for (int j = 0; j < nc; ++j) y[(ulong)i * a.co + o0 + j] = best[j];
}

// per-channel instance norm over time of x [w][t][c] + affine + leaky; one threadgroup (256) per channel and window
kernel void inst_norm(device float *x [[buffer(0)]], device const float *g [[buffer(1)]],
                      device const float *b [[buffer(2)]], constant uint2 &tc [[buffer(3)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  const uint T = tc.x, C = tc.y, ch = tgp.x, t = t2.x;
  x += (ulong)tgp.y * T * C;
  float s = 0.f;
  for (uint i = t; i < T; i += 256) s += x[(ulong)i * C + ch];
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (uint i = 0; i < 8; ++i) tot += red[i];
  const float mean = tot / T;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.f;
  for (uint i = t; i < T; i += 256) { const float d = x[(ulong)i * C + ch] - mean; v += d * d; }
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vt = 0.f;
  for (uint i = 0; i < 8; ++i) vt += red[i];
  const float scale = g[ch] * rsqrt(vt / T + 1e-5f);
  for (uint i = t; i < T; i += 256) x[(ulong)i * C + ch] = leaky((x[(ulong)i * C + ch] - mean) * scale + b[ch]);
}

// Both LSTM directions of every window: threadgroup (dir, window), 512 threads (one gate each).
// gates [2][nw][t][512] = x.W_ih^T; y [nw][t][256]; whT [2][128][512] half = W_hh transposed. Gate order i, f, g, o.
kernel void lstm2(device const float *gates [[buffer(0)]], device const half *whT [[buffer(1)]],
                  device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
                  constant uint2 &tn [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
                  uint2 j2 [[thread_position_in_threadgroup]]) {
  threadgroup float h[128], cell[128], g[512];
  const uint T = tn.x, rev = tgp.x, j = j2.x;
  if (j < 128) { h[j] = 0.f; cell[j] = 0.f; }
  const float bj = bias[rev * 512 + j];
  device const float *gin = gates + ((ulong)rev * tn.y + tgp.y) * T * 512;
  y += (ulong)tgp.y * T * 256;
  device const half *w = whT + (ulong)rev * 128 * 512;
  half wr[128];   // this gate's column of W_hh, kept in registers for all T steps
  for (int k = 0; k < 128; ++k) wr[k] = w[k * 512 + j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 0; step < T; ++step) {
    const uint at = rev ? T - 1 - step : step;
    float z = gin[(ulong)at * 512 + j] + bj;
    for (int k = 0; k < 128; ++k) z += h[k] * float(wr[k]);
    g[j] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j < 128) {
      cell[j] = sig(g[128 + j]) * cell[j] + sig(g[j]) * stanh(g[256 + j]);
      const float hn = sig(g[384 + j]) * stanh(cell[j]);
      h[j] = hn;
      y[(ulong)at * 256 + rev * 128 + j] = hn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct Im2colArgs { int h, t, ci, ks, st, oh, ot; };   // grid y = window: x [w][h][t][ci] -> cols [w][oh*ot][K]

// 2-D im2col, x [h][t][ci] -> cols [oh*ot][ci*k*k] half, order c, a, b (weight [co][ci][k][k])
kernel void im2col2d(device const float *x [[buffer(0)]], device half *cols [[buffer(1)]],
                     constant Im2colArgs &a [[buffer(2)]], device const float *fold [[buffer(3)]],
                     constant uint &mode [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  // mode: the input's pending batch norm (0 none, 1 bn, 2 bn + relu), as the bn kernel computes it
  // one thread per (output row, input channel): its k*k taps, contiguous in cols; neighbouring threads read
  // neighbouring channels of x
  const int kk = a.ks * a.ks, K = a.ci * kk, pad = a.ks / 2;
  const uint idx = gid.x;
  if (idx >= uint(a.oh * a.ot * a.ci)) return;
  x += (ulong)gid.y * a.h * a.t * a.ci; cols += (ulong)gid.y * a.oh * a.ot * K;
  const int row = idx / a.ci, c = idx % a.ci, f = row / a.ot, tm = row % a.ot;
  device half *o = cols + (ulong)row * K + c * kk;
  const float fs = fold[c], fb = fold[256 + c];
  for (int ab = 0; ab < kk; ++ab) {
    const int fh = f * a.st + ab / a.ks - pad, tt = tm * a.st + ab % a.ks - pad;
    float v = 0.f;
    if (fh >= 0 && fh < a.h && tt >= 0 && tt < a.t) {
      v = x[((ulong)fh * a.t + tt) * a.ci + c];
      if (mode) { const float zz = v * fs + fb; v = mode == 2 ? max(zz, 0.f) : zz; }
    }
    o[ab] = half(v);
  }
}

// Implicit-GEMM 3x3 conv (K = ci*9): each threadgroup builds its TM output rows' im2col tile, KC columns at a time,
// in threadgroup memory (im2col2d's values and order) and accumulates it into C with matmul2d, so the cols matrix
// (46 MB a window at stage 0) never goes to memory. Grid (co / TN, ceil(rows / TM), window), SG simdgroups.
template <int TM, int TN, int SG, int KC>
inline void conv3_tg(device const float *x, device half *W, device float *C, constant Im2colArgs &a,
                     device const float *fold, uint2 mc, uint3 tg, uint lid, threadgroup half *t) {
  const uint mode = mc.x; const int co = int(mc.y);
  const int kk = a.ks * a.ks, K = a.ci * kk, pad = a.ks / 2, rows = a.oh * a.ot, r0 = tg.y * TM;
  x += (ulong)tg.z * a.h * a.t * a.ci;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(W, dextents<int32_t, 2>(K, co));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C + (ulong)tg.z * rows * co, dextents<int32_t, 2>(co, rows));
  auto tc = c.slice(tg.x * TN, r0);
  for (int k0 = 0; k0 < K; k0 += KC) {
    if (k0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < uint(TM * KC); i += SG * 32) {
      const int lr = i / KC, kq = k0 + int(i % KC), cch = kq / kk, ab = kq % kk, row = r0 + lr;
      const int f = row / a.ot, tm = row % a.ot;
      const int fh = f * a.st + ab / a.ks - pad, tt = tm * a.st + ab % a.ks - pad;
      float v = 0.f;
      if (row < rows && fh >= 0 && fh < a.h && tt >= 0 && tt < a.t) {
        v = x[((ulong)fh * a.t + tt) * a.ci + cch];
        if (mode) { const float zz = v * fold[cch] + fold[256 + cch]; v = mode == 2 ? max(zz, 0.f) : zz; }
      }
      t[i] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> ta(t, dextents<int32_t, 2>(KC, TM));
    auto tb = b.slice(k0, tg.x * TN);
    if (k0 == 0) {
      constexpr auto d = matmul2d_descriptor(TM, TN, KC, false, true, false);
      matmul2d<d, execution_simdgroups<SG>> op; op.run(ta, tb, tc);
    } else {
      constexpr auto d = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<d, execution_simdgroups<SG>> op; op.run(ta, tb, tc);
    }
  }
}
#define CONV3_TG(NAME, TM, TN, SG, KC) \
kernel void NAME(device const float *x [[buffer(0)]], device half *W [[buffer(1)]], device float *C [[buffer(2)]], \
                 constant Im2colArgs &a [[buffer(3)]], device const float *fold [[buffer(4)]], constant uint2 &mc [[buffer(5)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) { \
  threadgroup half t[TM * KC]; conv3_tg<TM, TN, SG, KC>(x, W, C, a, fold, mc, tg, lid, t); }
// measured on the M5 Max, 2026-12-04 (busiest clip, 291 windows): stage 0 (co 32) 2.17 -> 1.90 s with 64 x 32 tiles
// and K in chunks of 32, stage 1 (co 64) -> 1.83 s with 64 x 64 and 64; stages 2-3 were slower every way (the fill
// is repeated per K chunk and matmul2d is inefficient on short chunks), so they keep im2col + GEMM. Each output
// is identical to im2col + gemm_nt: matmul2d gives the same result whatever the tile and K chunking.
CONV3_TG(conv3_64_32_32, 64, 32, 2, 32)
CONV3_TG(conv3_64_64_64, 64, 64, 2, 64)

// folded batch norm (+relu) on y [rows][co]: fold[0..255] scale, fold[256..511] offset
kernel void bn(device float *y [[buffer(0)]], device const float *fold [[buffer(1)]], constant uint3 &p [[buffer(2)]],
               uint i [[thread_position_in_grid]]) {
  const uint n = p.x, co = p.y, relu = p.z;
  if (i >= n) return;
  const uint c = i % co;
  const float z = y[i] * fold[c] + fold[256 + c];
  y[i] = relu ? max(z, 0.f) : z;
}

// z[i] = max(0, bn(z[i]) + skip[i]): the residual add, with the second conv's deferred batch norm (fold, as the bn kernel)
kernel void add_bn_relu(device float *z [[buffer(0)]], device const float *skip [[buffer(1)]], device const float *fold [[buffer(2)]],
                        constant uint2 &nc [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= nc.x) return;
  const uint c = i % nc.y;
  const float zz = z[i] * fold[c] + fold[256 + c];
  z[i] = max(0.f, zz + skip[i]);
}

// y[i] = leaky?(y[i] + b[i % cols])
kernel void bias_leaky(device float *y [[buffer(0)]], device const float *b [[buffer(1)]], constant uint3 &p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  const uint n = p.x, cols = p.y, act = p.z;
  if (i >= n) return;
  const float z = y[i] + b[i % cols];
  y[i] = act ? leaky(z) : z;
}
