// Compiled with -mavx2 -mavxvnni. Only called after runtime CPU detection (AVX-VNNI: Alder Lake and
// later client CPUs, Sapphire Rapids and later servers).
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace epzero::kernels {

// vpdpbusd multiplies 32 uint8 codes by 32 int8 weights and adds each group of four products
// straight into an int32 lane: one instruction per 32 dimensions.
std::int32_t sq8_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  std::size_t i = 0;
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  for (; i + 128 <= dim; i += 128) {
    acc0 = _mm256_dpbusd_avx_epi32(acc0, load(codes + i), load(w + i));
    acc1 = _mm256_dpbusd_avx_epi32(acc1, load(codes + i + 32), load(w + i + 32));
    acc2 = _mm256_dpbusd_avx_epi32(acc2, load(codes + i + 64), load(w + i + 64));
    acc3 = _mm256_dpbusd_avx_epi32(acc3, load(codes + i + 96), load(w + i + 96));
  }
  for (; i + 64 <= dim; i += 64) {
    acc0 = _mm256_dpbusd_avx_epi32(acc0, load(codes + i), load(w + i));
    acc1 = _mm256_dpbusd_avx_epi32(acc1, load(codes + i + 32), load(w + i + 32));
  }
  if (i + 32 <= dim) {
    acc0 = _mm256_dpbusd_avx_epi32(acc0, load(codes + i), load(w + i));
    i += 32;
  }
  // The tail in 16-, 8- and 4-byte loads, which read nothing past the codes. A 32-byte masked load
  // here lost 31% on 100 dimensions on a Cascade Lake Xeon (it also crosses a cache line), and a scalar
  // loop runs on every node scored.
  __m128i tail = _mm_setzero_si128();
  const auto dot128 = [&](__m128i c, __m128i x) { tail = _mm_dpbusd_avx_epi32(tail, c, x); };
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

// 4-bit codes (src/sq4.h): the AVX2 kernel's unpacking, with one vpdpbusd per 32 codes.
std::int32_t sq4_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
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
    acc0 = _mm256_dpbusd_avx_epi32(acc0, _mm256_and_si256(v0, mask), load(w + i));
    acc1 = _mm256_dpbusd_avx_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask), load(w + i + 32));
    acc2 = _mm256_dpbusd_avx_epi32(acc2, _mm256_and_si256(v1, mask), load(w + i + 64));
    acc3 = _mm256_dpbusd_avx_epi32(acc3, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask), load(w + i + 96));
  }
  if (i + 64 <= dim) {
    const __m256i v = load(codes);
    acc0 = _mm256_dpbusd_avx_epi32(acc0, _mm256_and_si256(v, mask), load(w + i));
    acc1 = _mm256_dpbusd_avx_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask), load(w + i + 32));
    i += 64;
    codes += 32;
  }
  __m128i tail = _mm_setzero_si128();
  if (i < dim) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i m = _mm_set1_epi8(0x0F);
    tail = _mm_dpbusd_avx_epi32(tail, _mm_and_si128(v, m), _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    tail = _mm_dpbusd_avx_epi32(tail, _mm_and_si128(_mm_srli_epi16(v, 4), m),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16)));
  }
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
  __m128i s = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)), tail);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

}  // namespace epzero::kernels

#endif
