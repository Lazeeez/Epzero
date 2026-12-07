// Compiled with -mavx2 -mfma. Only called after runtime CPU detection.
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace epzero::kernels {
namespace {

inline float hsum(__m256 v) noexcept {
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 sums = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

}  // namespace

// Four independent accumulators saturate dual FMA pipelines; 32 floats per iteration.
float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
    const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    acc3 = _mm256_fmadd_ps(d3, d3, acc3);
  }
  for (; i + 16 <= dim; i += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  if (i + 8 <= dim) {
    const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    acc0 = _mm256_fmadd_ps(d, d, acc0);
    i += 8;
  }
  float sum = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < dim; ++i) {
    const float d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

// 16 codes per iteration: widen uint8 -> int32 -> float, then FMA with the per-query weights.
float sq8_dot_avx2(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i));
    const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), c0, acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), c1, acc1);
  }
  if (i + 8 <= dim) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)), acc0);
    i += 8;
  }
  float dot = hsum(_mm256_add_ps(acc0, acc1));
  for (; i < dim; ++i) dot += w[i] * static_cast<float>(codes[i]);
  return dot;
}

float ip_avx2(const float* a, const float* b, std::size_t dim) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
  }
  for (; i + 16 <= dim; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  if (i + 8 <= dim) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    i += 8;
  }
  float dot = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < dim; ++i) {
    dot += a[i] * b[i];
  }
  return 1.0f - dot;
}

namespace {
inline void hsum4_f32(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float out[4]) noexcept {
  const __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
  const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
  const __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
  const __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
  const __m128 h01 = _mm_hadd_ps(s0, s1);
  const __m128 h23 = _mm_hadd_ps(s2, s3);
  _mm_storeu_ps(out, _mm_hadd_ps(h01, h23));
}
}  // namespace

void l2_x4_avx2(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    const __m256 d0 = _mm256_sub_ps(qv, _mm256_loadu_ps(b0 + i));
    const __m256 d1 = _mm256_sub_ps(qv, _mm256_loadu_ps(b1 + i));
    const __m256 d2 = _mm256_sub_ps(qv, _mm256_loadu_ps(b2 + i));
    const __m256 d3 = _mm256_sub_ps(qv, _mm256_loadu_ps(b3 + i));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    acc3 = _mm256_fmadd_ps(d3, d3, acc3);
  }
  hsum4_f32(acc0, acc1, acc2, acc3, out);
  for (; i < dim; ++i) {
    const float qi = q[i];
    const float d0 = qi - b0[i];
    const float d1 = qi - b1[i];
    const float d2 = qi - b2[i];
    const float d3 = qi - b3[i];
    out[0] += d0 * d0;
    out[1] += d1 * d1;
    out[2] += d2 * d2;
    out[3] += d3 * d3;
  }
}

void ip_x4_avx2(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    acc0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(b0 + i), acc0);
    acc1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(b1 + i), acc1);
    acc2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(b2 + i), acc2);
    acc3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(b3 + i), acc3);
  }
  hsum4_f32(acc0, acc1, acc2, acc3, out);
  for (; i < dim; ++i) {
    const float qi = q[i];
    out[0] += qi * b0[i];
    out[1] += qi * b1[i];
    out[2] += qi * b2[i];
    out[3] += qi * b3[i];
  }
  out[0] = 1.0f - out[0];
  out[1] = 1.0f - out[1];
  out[2] = 1.0f - out[2];
  out[3] = 1.0f - out[3];
}

// The same as rabitq_ip_scalar, with the hardware POPCNT instruction (every AVX2 CPU has it).
std::uint32_t rabitq_ip_popcnt(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept {
  std::uint32_t sum = 0;
  for (std::uint32_t j = 0; j < 4; ++j) {
    std::uint64_t count = 0;
    for (std::size_t w = 0; w < words; ++w) count += static_cast<std::uint64_t>(_mm_popcnt_u64(bits[w] & planes[j * words + w]));
    sum += static_cast<std::uint32_t>(count) << j;
  }
  return sum;
}

// 128 codes per iteration with 4 independent accumulators: maddubs multiplies uint8 codes by int8
// weights and adds adjacent pairs into int16 (at most 2 x 255 x 63, no saturation), madd widens to int32.
std::int32_t sq8_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  std::size_t i = 0;
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  for (; i + 128 <= dim; i += 128) {
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i), load(w + i)), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i + 32), load(w + i + 32)), ones));
    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i + 64), load(w + i + 64)), ones));
    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i + 96), load(w + i + 96)), ones));
  }
  for (; i + 64 <= dim; i += 64) {
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i), load(w + i)), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i + 32), load(w + i + 32)), ones));
  }
  if (i + 32 <= dim) {
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(load(codes + i), load(w + i)), ones));
    i += 32;
  }
  // The tail in 16-, 8- and 4-byte loads, which read nothing past the codes. A 32-byte masked load
  // here lost 31% on 100 dimensions on a Cascade Lake Xeon (it also crosses a cache line), and a scalar
  // loop runs on every node scored.
  __m128i tail = _mm_setzero_si128();
  const auto dot128 = [&](__m128i c, __m128i x) { tail = _mm_add_epi32(tail, _mm_madd_epi16(_mm_maddubs_epi16(c, x), _mm_set1_epi16(1))); };
  if (i + 16 <= dim) {
    dot128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    i += 16;
  }
  if (i + 8 <= dim) {
    dot128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i)), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + i)));
    i += 8;
  }
  if (i + 4 <= dim) {
    std::int32_t c = 0;
    std::int32_t x = 0;
    std::memcpy(&c, codes + i, 4);
    std::memcpy(&x, w + i, 4);
    dot128(_mm_cvtsi32_si128(c), _mm_cvtsi32_si128(x));
    i += 4;
  }
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
  __m128i s = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)), tail);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  std::int32_t dot = _mm_cvtsi128_si32(s);
  for (; i < dim; ++i) dot += static_cast<std::int32_t>(w[i]) * codes[i];
  return dot;
}

// 4-bit codes in src/sq4.h's layout (`dim` a multiple of 32): each 32-byte load holds 64 codes, the
// first 32 in the low nibbles and the last 32 in the high ones, already in weight order. Products are
// at most 2 x 15 x 127, so maddubs never saturates.
std::int32_t sq4_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i mask = _mm256_set1_epi8(0x0F);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 128 <= dim; i += 128, codes += 64) {
    const __m256i v0 = load(codes);
    const __m256i v1 = load(codes + 32);
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(v0, mask), load(w + i)), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v0, 4), mask), load(w + i + 32)), ones));
    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(v1, mask), load(w + i + 64)), ones));
    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v1, 4), mask), load(w + i + 96)), ones));
  }
  if (i + 64 <= dim) {
    const __m256i v = load(codes);
    const __m256i lo = _mm256_and_si256(v, mask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, load(w + i)), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, load(w + i + 32)), ones));
    i += 64;
    codes += 32;
  }
  __m128i tail = _mm_setzero_si128();
  if (i < dim) {  // a final block of 32 codes in 16 bytes
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i one = _mm_set1_epi16(1);
    const auto wl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const auto wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16));
    tail = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(v, m), wl), one),
                         _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m), wh), one));
  }
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
  __m128i s = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)), tail);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

namespace {
inline void hsum4_i32(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m128i t0, __m128i t1, __m128i t2, __m128i t3,
                      std::int32_t out[4]) noexcept {
  const __m128i s0 = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1)), t0);
  const __m128i s1 = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1)), t1);
  const __m128i s2 = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1)), t2);
  const __m128i s3 = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1)), t3);
  const __m128i h01 = _mm_hadd_epi32(s0, s1);
  const __m128i h23 = _mm_hadd_epi32(s2, s3);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_hadd_epi32(h01, h23));
}
}  // namespace

// 4-way batched SQ8 dot product: reuses query weights across 4 neighbor code vectors (8 YMM live).
void sq8_int_dot_x4_avx2(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i wv = load(w + i);
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(load(c0 + i), wv), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(load(c1 + i), wv), ones));
    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(load(c2 + i), wv), ones));
    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(load(c3 + i), wv), ones));
  }
  __m128i t0 = _mm_setzero_si128();
  __m128i t1 = _mm_setzero_si128();
  __m128i t2 = _mm_setzero_si128();
  __m128i t3 = _mm_setzero_si128();
  const __m128i ones128 = _mm_set1_epi16(1);
  const auto dot128 = [&](__m128i& acc, __m128i c, __m128i x) {
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(c, x), ones128));
  };
  if (i + 16 <= dim) {
    const __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    dot128(t0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + i)), wv);
    dot128(t1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i)), wv);
    dot128(t2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i)), wv);
    dot128(t3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3 + i)), wv);
    i += 16;
  }
  if (i + 8 <= dim) {
    const __m128i wv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + i));
    dot128(t0, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + i)), wv);
    dot128(t1, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i)), wv);
    dot128(t2, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i)), wv);
    dot128(t3, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c3 + i)), wv);
    i += 8;
  }
  if (i + 4 <= dim) {
    std::int32_t x = 0, v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    std::memcpy(&x, w + i, 4);
    std::memcpy(&v0, c0 + i, 4);
    std::memcpy(&v1, c1 + i, 4);
    std::memcpy(&v2, c2 + i, 4);
    std::memcpy(&v3, c3 + i, 4);
    const __m128i wv = _mm_cvtsi32_si128(x);
    dot128(t0, _mm_cvtsi32_si128(v0), wv);
    dot128(t1, _mm_cvtsi32_si128(v1), wv);
    dot128(t2, _mm_cvtsi32_si128(v2), wv);
    dot128(t3, _mm_cvtsi32_si128(v3), wv);
    i += 4;
  }
  hsum4_i32(acc0, acc1, acc2, acc3, t0, t1, t2, t3, out);
  for (; i < dim; ++i) {
    const std::int32_t wi = w[i];
    out[0] += wi * c0[i];
    out[1] += wi * c1[i];
    out[2] += wi * c2[i];
    out[3] += wi * c3[i];
  }
}

// 4-row batched matvec for query projection: loads quantized query once per 32 dims across 4 basis rows.
void sq8_int_matvec4_avx2(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                          const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                          std::int32_t out[4]) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i cv = load(codes + i);
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(cv, load(w0 + i)), ones));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(cv, load(w1 + i)), ones));
    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(cv, load(w2 + i)), ones));
    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(cv, load(w3 + i)), ones));
  }
  __m128i t0 = _mm_setzero_si128();
  __m128i t1 = _mm_setzero_si128();
  __m128i t2 = _mm_setzero_si128();
  __m128i t3 = _mm_setzero_si128();
  const __m128i ones128 = _mm_set1_epi16(1);
  const auto dot128 = [&](__m128i& acc, __m128i c, __m128i x) {
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(c, x), ones128));
  };
  if (i + 16 <= dim) {
    const __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i));
    dot128(t0, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i)));
    dot128(t1, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i)));
    dot128(t2, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + i)));
    dot128(t3, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + i)));
    i += 16;
  }
  if (i + 8 <= dim) {
    const __m128i cv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
    dot128(t0, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + i)));
    dot128(t1, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + i)));
    dot128(t2, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2 + i)));
    dot128(t3, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w3 + i)));
    i += 8;
  }
  if (i + 4 <= dim) {
    std::int32_t c = 0, x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    std::memcpy(&c, codes + i, 4);
    std::memcpy(&x0, w0 + i, 4);
    std::memcpy(&x1, w1 + i, 4);
    std::memcpy(&x2, w2 + i, 4);
    std::memcpy(&x3, w3 + i, 4);
    const __m128i cv = _mm_cvtsi32_si128(c);
    dot128(t0, cv, _mm_cvtsi32_si128(x0));
    dot128(t1, cv, _mm_cvtsi32_si128(x1));
    dot128(t2, cv, _mm_cvtsi32_si128(x2));
    dot128(t3, cv, _mm_cvtsi32_si128(x3));
    i += 4;
  }
  hsum4_i32(acc0, acc1, acc2, acc3, t0, t1, t2, t3, out);
  for (; i < dim; ++i) {
    const std::int32_t ci = codes[i];
    out[0] += static_cast<std::int32_t>(w0[i]) * ci;
    out[1] += static_cast<std::int32_t>(w1[i]) * ci;
    out[2] += static_cast<std::int32_t>(w2[i]) * ci;
    out[3] += static_cast<std::int32_t>(w3[i]) * ci;
  }
}

// 4-way batched SQ4 dot product: loads query weights wl/wh once per 64 codes (10 YMM live).
void sq4_int_dot_x4_avx2(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i mask = _mm256_set1_epi8(0x0F);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  const auto step = [&](__m256i& acc, const std::uint8_t* p, __m256i wl, __m256i wh) {
    const __m256i v = load(p);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(v, mask), wl), ones));
    acc = _mm256_add_epi32(
        acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), mask), wh), ones));
  };
  std::size_t i = 0;
  std::size_t off = 0;
  for (; i + 64 <= dim; i += 64, off += 32) {
    const __m256i wl = load(w + i);
    const __m256i wh = load(w + i + 32);
    step(acc0, c0 + off, wl, wh);
    step(acc1, c1 + off, wl, wh);
    step(acc2, c2 + off, wl, wh);
    step(acc3, c3 + off, wl, wh);
  }
  __m128i t0 = _mm_setzero_si128();
  __m128i t1 = _mm_setzero_si128();
  __m128i t2 = _mm_setzero_si128();
  __m128i t3 = _mm_setzero_si128();
  if (i < dim) {
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i one = _mm_set1_epi16(1);
    const __m128i wl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16));
    const auto tail32 = [&](const std::uint8_t* p) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
      return _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(v, m), wl), one),
                           _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m), wh), one));
    };
    t0 = tail32(c0 + off);
    t1 = tail32(c1 + off);
    t2 = tail32(c2 + off);
    t3 = tail32(c3 + off);
  }
  hsum4_i32(acc0, acc1, acc2, acc3, t0, t1, t2, t3, out);
}

}  // namespace epzero::kernels

#endif
