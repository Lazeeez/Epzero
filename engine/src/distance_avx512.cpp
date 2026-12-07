// Compiled with -mavx512f. Only called after runtime CPU detection.
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include "half.h"
#include "kernels.h"

namespace epzero::kernels {
namespace {

// Loads the final (dim % 16) floats with a mask, so there is no scalar tail loop.
inline __mmask16 tail_mask(std::size_t remaining) noexcept {
  return static_cast<__mmask16>((1u << remaining) - 1u);
}

}  // namespace

float l2_avx512(const float* a, const float* b, std::size_t dim) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
    const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
    const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  for (; i + 32 <= dim; i += 32) {
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
  }
  if (i + 16 <= dim) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    acc0 = _mm512_fmadd_ps(d, d, acc0);
    i += 16;
  }
  if (i < dim) {
    const __mmask16 m = tail_mask(dim - i);
    const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
    acc1 = _mm512_fmadd_ps(d, d, acc1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
}

float sq8_dot_avx512(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i));
    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 32));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(b0))), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(b0, 1))), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 32), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(b1))), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 48), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(b1, 1))), acc3);
  }
  for (; i + 32 <= dim; i += 32) {
    const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i));
    const __m512 c0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(bytes)));
    const __m512 c1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(bytes, 1)));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), c0, acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), c1, acc1);
  }
  if (i + 16 <= dim) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)), acc0);
    i += 16;
  }
  float dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
  for (; i < dim; ++i) dot += w[i] * static_cast<float>(codes[i]);
  return dot;
}

float ip_avx512(const float* a, const float* b, std::size_t dim) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), acc3);
  }
  for (; i + 32 <= dim; i += 32) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
  }
  if (i + 16 <= dim) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    i += 16;
  }
  if (i < dim) {
    const __mmask16 m = tail_mask(dim - i);
    acc1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), acc1);
  }
  return 1.0f - _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
}

namespace {
inline __m512 load_half_512(const std::uint16_t* p) noexcept {
  return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
}  // namespace

// 16 IEEE half floats per instruction via AVX-512F vcvtph2ps / vcvtps2ph.
void half_to_float_avx512(const std::uint16_t* in, float* out, std::size_t n) noexcept {
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) _mm512_storeu_ps(out + i, load_half_512(in + i));
  for (; i < n; ++i) out[i] = half::to_float(in[i]);
}

void float_to_half_avx512(const float* in, std::uint16_t* out, std::size_t n) noexcept {
  constexpr int kRound = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm512_cvtps_ph(_mm512_loadu_ps(in + i), kRound));
  }
  for (; i < n; ++i) out[i] = half::from_float(in[i]);
}

float l2_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), load_half_512(b + i));
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), load_half_512(b + i + 16));
    const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), load_half_512(b + i + 32));
    const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), load_half_512(b + i + 48));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  for (; i + 32 <= dim; i += 32) {
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), load_half_512(b + i));
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), load_half_512(b + i + 16));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
  }
  if (i + 16 <= dim) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), load_half_512(b + i));
    acc0 = _mm512_fmadd_ps(d, d, acc0);
    i += 16;
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
  for (; i < dim; ++i) {
    const float d = a[i] - half::to_float(b[i]);
    sum += d * d;
  }
  return sum;
}

float ip_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_half_512(b + i), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), load_half_512(b + i + 16), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), load_half_512(b + i + 32), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), load_half_512(b + i + 48), acc3);
  }
  for (; i + 32 <= dim; i += 32) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_half_512(b + i), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), load_half_512(b + i + 16), acc1);
  }
  if (i + 16 <= dim) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_half_512(b + i), acc0);
    i += 16;
  }
  float dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
  for (; i < dim; ++i) dot += a[i] * half::to_float(b[i]);
  return 1.0f - dot;
}

void l2_x4_avx512(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512 qv = _mm512_loadu_ps(q + i);
    const __m512 d0 = _mm512_sub_ps(qv, _mm512_loadu_ps(b0 + i));
    const __m512 d1 = _mm512_sub_ps(qv, _mm512_loadu_ps(b1 + i));
    const __m512 d2 = _mm512_sub_ps(qv, _mm512_loadu_ps(b2 + i));
    const __m512 d3 = _mm512_sub_ps(qv, _mm512_loadu_ps(b3 + i));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  if (i < dim) {
    const __mmask16 m = tail_mask(dim - i);
    const __m512 qv = _mm512_maskz_loadu_ps(m, q + i);
    const __m512 d0 = _mm512_sub_ps(qv, _mm512_maskz_loadu_ps(m, b0 + i));
    const __m512 d1 = _mm512_sub_ps(qv, _mm512_maskz_loadu_ps(m, b1 + i));
    const __m512 d2 = _mm512_sub_ps(qv, _mm512_maskz_loadu_ps(m, b2 + i));
    const __m512 d3 = _mm512_sub_ps(qv, _mm512_maskz_loadu_ps(m, b3 + i));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  out[0] = _mm512_reduce_add_ps(acc0);
  out[1] = _mm512_reduce_add_ps(acc1);
  out[2] = _mm512_reduce_add_ps(acc2);
  out[3] = _mm512_reduce_add_ps(acc3);
}

void ip_x4_avx512(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512 qv = _mm512_loadu_ps(q + i);
    acc0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(b0 + i), acc0);
    acc1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(b1 + i), acc1);
    acc2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(b2 + i), acc2);
    acc3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(b3 + i), acc3);
  }
  if (i < dim) {
    const __mmask16 m = tail_mask(dim - i);
    const __m512 qv = _mm512_maskz_loadu_ps(m, q + i);
    acc0 = _mm512_fmadd_ps(qv, _mm512_maskz_loadu_ps(m, b0 + i), acc0);
    acc1 = _mm512_fmadd_ps(qv, _mm512_maskz_loadu_ps(m, b1 + i), acc1);
    acc2 = _mm512_fmadd_ps(qv, _mm512_maskz_loadu_ps(m, b2 + i), acc2);
    acc3 = _mm512_fmadd_ps(qv, _mm512_maskz_loadu_ps(m, b3 + i), acc3);
  }
  out[0] = 1.0f - _mm512_reduce_add_ps(acc0);
  out[1] = 1.0f - _mm512_reduce_add_ps(acc1);
  out[2] = 1.0f - _mm512_reduce_add_ps(acc2);
  out[3] = 1.0f - _mm512_reduce_add_ps(acc3);
}

void l2_half_x4_avx512(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512 qv = _mm512_loadu_ps(q + i);
    const __m512 d0 = _mm512_sub_ps(qv, load_half_512(b0 + i));
    const __m512 d1 = _mm512_sub_ps(qv, load_half_512(b1 + i));
    const __m512 d2 = _mm512_sub_ps(qv, load_half_512(b2 + i));
    const __m512 d3 = _mm512_sub_ps(qv, load_half_512(b3 + i));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  float s0 = _mm512_reduce_add_ps(acc0);
  float s1 = _mm512_reduce_add_ps(acc1);
  float s2 = _mm512_reduce_add_ps(acc2);
  float s3 = _mm512_reduce_add_ps(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    const float d0 = qi - half::to_float(b0[i]);
    const float d1 = qi - half::to_float(b1[i]);
    const float d2 = qi - half::to_float(b2[i]);
    const float d3 = qi - half::to_float(b3[i]);
    s0 += d0 * d0;
    s1 += d1 * d1;
    s2 += d2 * d2;
    s3 += d3 * d3;
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
}

void ip_half_x4_avx512(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512 qv = _mm512_loadu_ps(q + i);
    acc0 = _mm512_fmadd_ps(qv, load_half_512(b0 + i), acc0);
    acc1 = _mm512_fmadd_ps(qv, load_half_512(b1 + i), acc1);
    acc2 = _mm512_fmadd_ps(qv, load_half_512(b2 + i), acc2);
    acc3 = _mm512_fmadd_ps(qv, load_half_512(b3 + i), acc3);
  }
  float s0 = _mm512_reduce_add_ps(acc0);
  float s1 = _mm512_reduce_add_ps(acc1);
  float s2 = _mm512_reduce_add_ps(acc2);
  float s3 = _mm512_reduce_add_ps(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    s0 += qi * half::to_float(b0[i]);
    s1 += qi * half::to_float(b1[i]);
    s2 += qi * half::to_float(b2[i]);
    s3 += qi * half::to_float(b3[i]);
  }
  out[0] = 1.0f - s0;
  out[1] = 1.0f - s1;
  out[2] = 1.0f - s2;
  out[3] = 1.0f - s3;
}

}  // namespace epzero::kernels

#endif
