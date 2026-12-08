// Metal kernels for Qwen3-ASR-1.7B on Apple silicon (qwen3_asr_metal.m):
// GEMMs through the Metal 4 tensor op matmul2d (the GPU's neural accelerators),
// the 8-bit decoder weights (MLX affine, group 64) read directly by a matrix-vector kernel for decoding.
// Compiled at run time with MTLLanguageVersion4_0.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { int m, n, k, pad; };

// C[m][n] = A[m][k] . B[n][k]^T, half in, float out
kernel void gemm_nt(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                    constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> a(A, dextents<int32_t, 2>(g.k, g.m));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(B, dextents<int32_t, 2>(g.k, g.n));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C, dextents<int32_t, 2>(g.n, g.m));
  constexpr auto d = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto ta = a.slice(0, tg.y * 64);
  auto tb = b.slice(0, tg.x * 32);
  auto tc = c.slice(tg.x * 32, tg.y * 64);
  op.run(ta, tb, tc);
}

// gemm_nt with other tile shapes, chosen per machine (gemm() in qwen3_asr_metal.m; Q3_GEMM_TILE overrides): the same
// result whatever the tile (matmul2d), only the speed differs. `--bench` with Q3_BENCH_GEMM=1 times every one.
#define Q3_GEMM_TILE(NAME, TM, TN, SG) \
kernel void NAME(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]], \
                 constant GemmArgs &g [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) { \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> a(A, dextents<int32_t, 2>(g.k, g.m)); \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> b(B, dextents<int32_t, 2>(g.k, g.n)); \
  tensor<device float, dextents<int32_t, 2>, tensor_inline> c(C, dextents<int32_t, 2>(g.n, g.m)); \
  constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false); \
  matmul2d<d, execution_simdgroups<SG>> op; \
  auto ta = a.slice(0, tg.y * TM); auto tb = b.slice(0, tg.x * TN); auto tc = c.slice(tg.x * TN, tg.y * TM); \
  op.run(ta, tb, tc); }
Q3_GEMM_TILE(gemm_nt_16x16s1, 16, 16, 1)
Q3_GEMM_TILE(gemm_nt_8x16s1, 8, 16, 1)
Q3_GEMM_TILE(gemm_nt_32x16s1, 32, 16, 1)
Q3_GEMM_TILE(gemm_nt_32x16s2, 32, 16, 2)
Q3_GEMM_TILE(gemm_nt_32x32s1, 32, 32, 1)
Q3_GEMM_TILE(gemm_nt_32x32s4, 32, 32, 4)
Q3_GEMM_TILE(gemm_nt_64x32s2, 64, 32, 2)
Q3_GEMM_TILE(gemm_nt_64x64s4, 64, 64, 4)
Q3_GEMM_TILE(gemm_nt_128x32s4, 128, 32, 4)
Q3_GEMM_TILE(gemm_nt_128x64s4, 128, 64, 4)

inline float erf_as(float x) {
  const float s = x < 0.f ? -1.f : 1.f;
  x = fabs(x);
  const float t = 1.f / (1.f + 0.3275911f * x);
  const float y = 1.f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);
  return s * y;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_as(x * 0.70710678118654752440f)); }
inline float bf(ushort u) { return as_type<float>((uint)u << 16); }

kernel void bf16_to_half(device const ushort *in [[buffer(0)]], device half *out [[buffer(1)]], constant uint &n [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) { if (i < n) out[i] = half(bf(in[i])); }
kernel void bf16_to_float(device const ushort *in [[buffer(0)]], device float *out [[buffer(1)]], constant uint &n [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) { if (i < n) out[i] = bf(in[i]); }
kernel void f2h(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                uint i [[thread_position_in_grid]]) { if (i < n) y[i] = half(x[i]); }

// p = {n, cols, act, has_res}: v = y + bias; act 1 = GELU; has_res: res += v else y = v; yh (if bound) = half(v)
kernel void bias_act(device float *y [[buffer(0)]], device const float *b [[buffer(1)]], device float *res [[buffer(2)]],
                     device half *yh [[buffer(3)]], constant uint4 &p [[buffer(4)]], constant uint &flags [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= p.x) return;
  float v = y[i] + ((flags & 1) ? b[i % p.y] : 0.0f);
  if (p.z == 1) v = gelu(v);
  if (p.w) res[i] += v; else y[i] = v;
  if (flags & 2) yh[i] = half(v);
}

// one threadgroup (256) per row: LayerNorm (flags & 1) or RMSNorm; out half (flags & 2) and/or float (flags & 4)
kernel void norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *b [[buffer(2)]],
                 device half *yh [[buffer(3)]], device float *yf [[buffer(4)]], constant uint &width [[buffer(5)]],
                 constant float &eps [[buffer(6)]], constant uint &flags [[buffer(7)]],
                 uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s1[8], s2[8];
  device const float *r = x + (size_t)row * width;
  float a = 0, a2 = 0;
  for (uint i = t; i < width; i += 256) { float v = r[i]; a += v; a2 += v * v; }
  a = simd_sum(a); a2 = simd_sum(a2);
  if (lane == 0) { s1[sg] = a; s2[sg] = a2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0, sum2 = 0;
  for (int k = 0; k < 8; ++k) { sum += s1[k]; sum2 += s2[k]; }
  float mean = 0, inv;
  bool ln = flags & 1;
  if (ln) { mean = sum / width; inv = rsqrt(max(sum2 / width - mean * mean, 0.0f) + eps); }
  else inv = rsqrt(sum2 / width + eps);
  for (uint i = t; i < width; i += 256) {
    float v = (r[i] - mean) * inv * w[i] + (ln ? b[i] : 0.0f);
    if (flags & 2) yh[(size_t)row * width + i] = half(v);
    if (flags & 4) yf[(size_t)row * width + i] = v;
  }
}

// NHWC im2col, 3x3 stride 2 pad 1: x [b][H][W][C] -> cols [b*Ho*Wo][kp] (first 9*C = [3][3][C], rest zero);
// p = {H, W, C, Ho}, q = {Wo, rows, kp}
kernel void im2col(device const float *x [[buffer(0)]], device half *cols [[buffer(1)]], constant uint4 &p [[buffer(2)]],
                   constant uint4 &q [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  uint kp = q.z; if (i >= q.y * kp) return;
  uint H = p.x, W = p.y, C = p.z, Ho = p.w, Wo = q.x;
  uint e = i % kp, r = i / kp;
  if (e >= 9 * C) { cols[i] = half(0.0f); return; }
  uint c = e % C; uint kk = e / C; uint kw = kk % 3, kh = kk / 3;
  uint wo = r % Wo; r /= Wo; uint ho = r % Ho; uint b = r / Ho;
  int h = int(ho) * 2 - 1 + int(kh), w = int(wo) * 2 - 1 + int(kw);
  float v = (h >= 0 && h < int(H) && w >= 0 && w < int(W)) ? x[((size_t)(b * H + h) * W + w) * C + c] : 0.0f;
  cols[i] = half(v);
}
// conv3 output [b][16][13][480] -> [b*13][480*16] (c*16 + f)
kernel void flatten(device const float *x [[buffer(0)]], device half *out [[buffer(1)]], constant uint &total [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= total) return;
  uint f = i % 16; uint r = i / 16; uint c = r % 480; r /= 480; uint t = r % 13; uint b = r / 13;
  out[i] = half(x[((size_t)(b * 16 + f) * 13 + t) * 480 + c]);
}
kernel void add_pos(device const float *co [[buffer(0)]], device const float *pos [[buffer(1)]],
                    device const int *src [[buffer(2)]], device const int *pt [[buffer(3)]], device float *out [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  for (uint i = t; i < 1024; i += 256) out[(size_t)row * 1024 + i] = co[(size_t)src[row] * 1024 + i] + pos[pt[row] * 1024 + i];
}

// attention for one query row and head over float K/V rows [lo, hi); p = {qs, ks, vs, os}, d = {dim, group}
kernel void attend(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
                   device const int *lo [[buffer(3)]], device const int *hi [[buffer(4)]], device float *out [[buffer(5)]],
                   constant uint4 &p [[buffer(6)]], constant uint2 &d [[buffer(7)]], constant float &scale [[buffer(8)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint2 tp [[thread_position_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sc[1024]; threadgroup float qv[128]; threadgroup float red[4];
  uint t = tp.x;
  uint row = tg.x, h = tg.y, dim = d.x, kh = h / d.y;
  int a = lo[row], n = hi[row] - a;
  for (uint i = t; i < dim; i += 128) qv[i] = q[(size_t)row * p.x + h * dim + i] * scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (int j = t; j < n; j += 128) {
    device const float *kr = k + (size_t)(a + j) * p.y + kh * dim;
    float s = 0; for (uint i = 0; i < dim; ++i) s += qv[i] * kr[i];
    sc[j] = s; mx = max(mx, s);
  }
  mx = simd_max(mx); if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = max(max(red[0], red[1]), max(red[2], red[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (int j = t; j < n; j += 128) { float e = exp(sc[j] - mx); sc[j] = e; sum += e; }
  sum = simd_sum(sum); if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = red[0] + red[1] + red[2] + red[3];
  for (uint i = t; i < dim; i += 128) {
    float acc = 0;
    for (int j = 0; j < n; ++j) acc += sc[j] * v[(size_t)(a + j) * p.z + kh * dim + i];
    out[(size_t)row * p.w + h * dim + i] = acc / sum;
  }
}

constant uint L = 28, QH = 16, KVH = 8, HD = 128, MAXSEQ = 1024;
inline size_t kv_off(uint seq, uint layer, uint which, uint kh) { return ((((size_t)seq * L + layer) * 2 + which) * KVH + kh) * MAXSEQ * HD; }

// attention over the half KV cache of seq[row], keys 0..len[row]-1
kernel void attend_cache(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]],
                         device const int *seq [[buffer(2)]], device const int *len [[buffer(3)]], device float *out [[buffer(4)]],
                         constant uint &layer [[buffer(5)]], constant float &scale [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint2 tp [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sc[1024]; threadgroup float qv[128]; threadgroup float red[4];
  uint t = tp.x;
  uint row = tg.x, h = tg.y, kh = h / (QH / KVH); int n = len[row];
  device const half *K = kv + kv_off(seq[row], layer, 0, kh), *V = kv + kv_off(seq[row], layer, 1, kh);
  qv[t] = q[(size_t)row * QH * HD + h * HD + t] * scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (int j = t; j < n; j += 128) {
    device const half4 *kr = (device const half4 *)(K + (size_t)j * HD);
    float s = 0; for (uint i = 0; i < HD / 4; ++i) { float4 f = float4(kr[i]); s += qv[4*i] * f.x + qv[4*i+1] * f.y + qv[4*i+2] * f.z + qv[4*i+3] * f.w; }
    sc[j] = s; mx = max(mx, s);
  }
  mx = simd_max(mx); if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = max(max(red[0], red[1]), max(red[2], red[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (int j = t; j < n; j += 128) { float e = exp(sc[j] - mx); sc[j] = e; sum += e; }
  sum = simd_sum(sum); if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = red[0] + red[1] + red[2] + red[3];
  float acc = 0;
  for (int j = 0; j < n; ++j) acc += sc[j] * float(V[(size_t)j * HD + t]);
  out[(size_t)row * QH * HD + h * HD + t] = acc / sum;
}

// per-head RMSNorm of q and k, RoPE at pos[row]; k, v stored to the cache. Grid (rows, QH + KVH), 64 threads.
kernel void qk_rope_store(device float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
                          device const float *qn [[buffer(3)]], device const float *kn [[buffer(4)]],
                          device const float *cs [[buffer(5)]], device const float *sn [[buffer(6)]],
                          device const int *seq [[buffer(7)]], device const int *pos [[buffer(8)]], device half *kv [[buffer(9)]],
                          constant uint &layer [[buffer(10)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint2 tp [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[2];
  uint i = tp.x;
  uint row = tg.x, h = tg.y, p = pos[row];
  bool isq = h < QH; uint hh = isq ? h : h - QH;
  device const float *src = isq ? q + (size_t)row * QH * HD + hh * HD : k + (size_t)row * KVH * HD + hh * HD;
  device const float *w = isq ? qn : kn;
  float a = src[i], b = src[i + 64];
  float ss = simd_sum(a * a + b * b); if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((red[0] + red[1]) / HD + 1e-6f);
  a *= inv * w[i]; b *= inv * w[i + 64];
  float c = cs[p * 64 + i], s = sn[p * 64 + i];
  float ra = a * c - b * s, rb = b * c + a * s;
  if (isq) { q[(size_t)row * QH * HD + hh * HD + i] = ra; q[(size_t)row * QH * HD + hh * HD + i + 64] = rb; }
  else {
    device half *K = kv + kv_off(seq[row], layer, 0, hh) + (size_t)p * HD;
    device half *V = kv + kv_off(seq[row], layer, 1, hh) + (size_t)p * HD;
    K[i] = half(ra); K[i + 64] = half(rb);
    device const float *vr = v + (size_t)row * KVH * HD + hh * HD;
    V[i] = half(vr[i]); V[i + 64] = half(vr[i + 64]);
  }
}

// 8-bit affine (group 64) -> half, one thread per uint32 (4 weights); p = {rows, cols}
kernel void dequant(device const uint *q [[buffer(0)]], device const ushort *s [[buffer(1)]], device const ushort *z [[buffer(2)]],
                    device half4 *out [[buffer(3)]], constant uint2 &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint words = p.x * (p.y / 4); if (i >= words) return;
  uint r = i / (p.y / 4), w = i % (p.y / 4), g = (w * 4) / 64, G = p.y / 64;
  float sc = bf(s[r * G + g]), zb = bf(z[r * G + g]);
  uint u = q[i];
  out[i] = half4(float(u & 255) * sc + zb, float((u >> 8) & 255) * sc + zb, float((u >> 16) & 255) * sc + zb, float(u >> 24) * sc + zb);
}

// y[b][r] = sum_k W[r][k] x[b][k], nb <= 8: one simdgroup per row, each lane 16 weights (uint4) per step; p = {rows, cols, nb}
kernel void qmv(device const uint4 *q [[buffer(0)]], device const ushort *s [[buffer(1)]], device const ushort *z [[buffer(2)]],
                device const float4 *x [[buffer(3)]], device float *y [[buffer(4)]], constant uint4 &p [[buffer(5)]],
                uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  uint row = tg * nsg + sg; if (row >= p.x) return;
  uint cols = p.y, nb = p.z, n16 = cols / 16, G = cols / 64;
  device const uint4 *qr = q + (size_t)row * n16;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint c = lane; c < n16; c += 32) {
    uint4 u = qr[c];
    float sc = bf(s[(size_t)row * G + (c >> 2)]), zb = bf(z[(size_t)row * G + (c >> 2)]);
    float4 w0 = float4(u.x & 255, (u.x >> 8) & 255, (u.x >> 16) & 255, u.x >> 24);
    float4 w1 = float4(u.y & 255, (u.y >> 8) & 255, (u.y >> 16) & 255, u.y >> 24);
    float4 w2 = float4(u.z & 255, (u.z >> 8) & 255, (u.z >> 16) & 255, u.z >> 24);
    float4 w3 = float4(u.w & 255, (u.w >> 8) & 255, (u.w >> 16) & 255, u.w >> 24);
    for (uint b = 0; b < nb; ++b) {
      device const float4 *xv = x + (size_t)b * (cols / 4) + c * 4;
      float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
      float d = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
      float t = dot(x0 + x1 + x2 + x3, float4(1));
      acc[b] += sc * d + zb * t;
    }
  }
  for (uint b = 0; b < nb; ++b) {
    float v = simd_sum(acc[b]);
    if (lane == 0) y[(size_t)b * p.x + row] = v;
  }
}

// qmv with R rows per simdgroup, nb <= 8: each activation load is used for R rows (the one-row kernel read 64 bytes of
// activations per 16 bytes of weights). Every row sums in the same order as qmv: identical results.
template <uint R>
inline void qmv_rows(device const uint4 *q, device const ushort *s, device const ushort *z, device const float4 *x,
                     device float *y, constant uint4 &p, uint row0, uint lane) {
  uint cols = p.y, nb = p.z, n16 = cols / 16, G = cols / 64;
  float acc[R][8];
  for (uint r = 0; r < R; ++r) for (uint b = 0; b < 8; ++b) acc[r][b] = 0;
  for (uint c = lane; c < n16; c += 32) {
    float4 w[R][4]; float sc[R], zb[R];
    for (uint r = 0; r < R; ++r) {
      uint row = min(row0 + r, p.x - 1);
      uint4 u = q[(size_t)row * n16 + c];
      sc[r] = bf(s[(size_t)row * G + (c >> 2)]); zb[r] = bf(z[(size_t)row * G + (c >> 2)]);
      w[r][0] = float4(u.x & 255, (u.x >> 8) & 255, (u.x >> 16) & 255, u.x >> 24);
      w[r][1] = float4(u.y & 255, (u.y >> 8) & 255, (u.y >> 16) & 255, u.y >> 24);
      w[r][2] = float4(u.z & 255, (u.z >> 8) & 255, (u.z >> 16) & 255, u.z >> 24);
      w[r][3] = float4(u.w & 255, (u.w >> 8) & 255, (u.w >> 16) & 255, u.w >> 24);
    }
    for (uint b = 0; b < nb; ++b) {
      device const float4 *xv = x + (size_t)b * (cols / 4) + c * 4;
      float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
      float t = dot(x0 + x1 + x2 + x3, float4(1));
      for (uint r = 0; r < R; ++r) {
        float d = dot(w[r][0], x0) + dot(w[r][1], x1) + dot(w[r][2], x2) + dot(w[r][3], x3);
        acc[r][b] += sc[r] * d + zb[r] * t;
      }
    }
  }
  for (uint r = 0; r < R; ++r) {
    if (row0 + r >= p.x) break;
    for (uint b = 0; b < nb; ++b) {
      float v = simd_sum(acc[r][b]);
      if (lane == 0) y[(size_t)b * p.x + row0 + r] = v;
    }
  }
}
kernel void qmv4(device const uint4 *q [[buffer(0)]], device const ushort *s [[buffer(1)]], device const ushort *z [[buffer(2)]],
                 device const float4 *x [[buffer(3)]], device float *y [[buffer(4)]], constant uint4 &p [[buffer(5)]],
                 uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  uint row0 = (tg * nsg + sg) * 4; if (row0 >= p.x) return;
  qmv_rows<4>(q, s, z, x, y, p, row0, lane);
}
kernel void qmv2(device const uint4 *q [[buffer(0)]], device const ushort *s [[buffer(1)]], device const ushort *z [[buffer(2)]],
                 device const float4 *x [[buffer(3)]], device float *y [[buffer(4)]], constant uint4 &p [[buffer(5)]],
                 uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  uint row0 = (tg * nsg + sg) * 2; if (row0 >= p.x) return;
  qmv_rows<2>(q, s, z, x, y, p, row0, lane);
}

kernel void embed(device const uint *q [[buffer(0)]], device const ushort *s [[buffer(1)]], device const ushort *z [[buffer(2)]],
                  device const int *tok [[buffer(3)]], device float *x [[buffer(4)]],
                  uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  int id = tok[row]; if (id < 0) return;
  for (uint k = t; k < 2048; k += 256) {
    uint u = q[(size_t)id * 512 + k / 4];
    float v = float((u >> (8 * (k & 3))) & 255);
    x[(size_t)row * 2048 + k] = v * bf(s[(size_t)id * 32 + k / 64]) + bf(z[(size_t)id * 32 + k / 64]);
  }
}
kernel void silu_mul(device float *g [[buffer(0)]], device const float *u [[buffer(1)]], device half *oh [[buffer(2)]],
                     constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.x) return;
  float a = g[i]; float v = a / (1.0f + exp(-a)) * u[i];
  if (p.y) oh[i] = half(v); else g[i] = v;
}
kernel void add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                uint i [[thread_position_in_grid]]) { if (i < n) x[i] += y[i]; }
kernel void argmax(device const float *l [[buffer(0)]], device int *best [[buffer(1)]], constant uint &n [[buffer(2)]],
                   uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup float bv[256]; threadgroup int bi[256];
  device const float *r = l + (size_t)row * n;
  float v = -INFINITY; int idx = 0;
  for (uint i = t; i < n; i += 256) if (r[i] > v) { v = r[i]; idx = i; }
  bv[t] = v; bi[t] = idx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s; s >>= 1) {
    if (t < s && (bv[t + s] > bv[t] || (bv[t + s] == bv[t] && bi[t + s] < bi[t]))) { bv[t] = bv[t + s]; bi[t] = bi[t + s]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) best[row] = bi[0];
}
