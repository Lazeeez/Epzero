// Compiled with -mavx2 -mfma -mf16c. Only called after runtime CPU detection (AVX2 and F16C).
// The re-rank against full vectors stored as half floats (HnswParams::half_vectors): each 8 halves
// widen to floats in one instruction, so reading half the bytes costs almost nothing in arithmetic.
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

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

// One half to float (MSVC has no _cvtsh_ss shortcut).
inline float half_to_float(std::uint16_t h) noexcept { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

inline __m256 load_half(const std::uint16_t* p) noexcept {
  return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

}  // namespace

// 8 halves per instruction; the building and refining passes widen a whole vector for each pair they compare.
void half_to_float_f16c(const std::uint16_t* in, float* out, std::size_t n) noexcept {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, load_half(in + i));
  for (; i < n; ++i) out[i] = half_to_float(in[i]);
}

void float_to_half_f16c(const float* in, std::uint16_t* out, std::size_t n) noexcept {
  constexpr int kRound = _MM_FROUND_TO_NEAREST_INT;
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm256_cvtps_ph(_mm256_loadu_ps(in + i), kRound));
  }
  for (; i < n; ++i) {
    out[i] = static_cast<std::uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(in[i]), kRound), 0));
  }
}

float l2_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), load_half(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), load_half(b + i + 8));
    const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), load_half(b + i + 16));
    const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), load_half(b + i + 24));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    acc3 = _mm256_fmadd_ps(d3, d3, acc3);
  }
  for (; i + 16 <= dim; i += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), load_half(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), load_half(b + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  if (i + 8 <= dim) {
    const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), load_half(b + i));
    acc0 = _mm256_fmadd_ps(d, d, acc0);
    i += 8;
  }
  float sum = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < dim; ++i) {
    const float d = a[i] - half_to_float(b[i]);
    sum += d * d;
  }
  return sum;
}

float ip_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), load_half(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), load_half(b + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), load_half(b + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), load_half(b + i + 24), acc3);
  }
  for (; i + 16 <= dim; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), load_half(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), load_half(b + i + 8), acc1);
  }
  if (i + 8 <= dim) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), load_half(b + i), acc0);
    i += 8;
  }
  float dot = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < dim; ++i) dot += a[i] * half_to_float(b[i]);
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

void l2_half_x4_f16c(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    const __m256 d0 = _mm256_sub_ps(qv, load_half(b0 + i));
    const __m256 d1 = _mm256_sub_ps(qv, load_half(b1 + i));
    const __m256 d2 = _mm256_sub_ps(qv, load_half(b2 + i));
    const __m256 d3 = _mm256_sub_ps(qv, load_half(b3 + i));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    acc3 = _mm256_fmadd_ps(d3, d3, acc3);
  }
  hsum4_f32(acc0, acc1, acc2, acc3, out);
  for (; i < dim; ++i) {
    const float qi = q[i];
    const float d0 = qi - half_to_float(b0[i]);
    const float d1 = qi - half_to_float(b1[i]);
    const float d2 = qi - half_to_float(b2[i]);
    const float d3 = qi - half_to_float(b3[i]);
    out[0] += d0 * d0;
    out[1] += d1 * d1;
    out[2] += d2 * d2;
    out[3] += d3 * d3;
  }
}

void ip_half_x4_f16c(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    acc0 = _mm256_fmadd_ps(qv, load_half(b0 + i), acc0);
    acc1 = _mm256_fmadd_ps(qv, load_half(b1 + i), acc1);
    acc2 = _mm256_fmadd_ps(qv, load_half(b2 + i), acc2);
    acc3 = _mm256_fmadd_ps(qv, load_half(b3 + i), acc3);
  }
  hsum4_f32(acc0, acc1, acc2, acc3, out);
  for (; i < dim; ++i) {
    const float qi = q[i];
    out[0] += qi * half_to_float(b0[i]);
    out[1] += qi * half_to_float(b1[i]);
    out[2] += qi * half_to_float(b2[i]);
    out[3] += qi * half_to_float(b3[i]);
  }
  out[0] = 1.0f - out[0];
  out[1] = 1.0f - out[1];
  out[2] = 1.0f - out[2];
  out[3] = 1.0f - out[3];
}

}  // namespace epzero::kernels

#endif
