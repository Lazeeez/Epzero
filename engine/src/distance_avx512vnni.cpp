// Compiled with -mavx512f -mavx512bw -mavx512vnni. Only called after runtime CPU detection
// (AVX-512 VNNI: Cascade Lake and later Xeons, Ice Lake and later client CPUs).
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include "kernels.h"

namespace epzero::kernels {

// vpdpbusd on 64 bytes: 64 uint8 codes times 64 int8 weights, summed in fours into int32 lanes.
// The tail is a masked load, so there is no scalar loop.
std::int32_t sq8_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  std::size_t i = 0;
  for (; i + 256 <= dim; i += 256) {
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(codes + i), _mm512_loadu_si512(w + i));
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(codes + i + 64), _mm512_loadu_si512(w + i + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(codes + i + 128), _mm512_loadu_si512(w + i + 128));
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(codes + i + 192), _mm512_loadu_si512(w + i + 192));
  }
  for (; i + 128 <= dim; i += 128) {
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(codes + i), _mm512_loadu_si512(w + i));
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(codes + i + 64), _mm512_loadu_si512(w + i + 64));
  }
  if (i + 64 <= dim) {
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(codes + i), _mm512_loadu_si512(w + i));
    i += 64;
  }
  if (i < dim) {
    const __mmask64 m = (dim - i) >= 64 ? ~__mmask64{0} : ((__mmask64{1} << (dim - i)) - 1);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_maskz_loadu_epi8(m, codes + i), _mm512_maskz_loadu_epi8(m, w + i));
  }
  return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3)));
}

// 4-way batched SQ8 dot product: loads query weights once per 64 dims and scores 4 code vectors.
void sq8_int_dot_x4_avx512vnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                               const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                               std::int32_t out[4]) noexcept {
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  std::size_t i = 0;
  for (; i + 128 <= dim; i += 128) {
    const __m512i w0 = _mm512_loadu_si512(w + i);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(c0 + i), w0);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(c1 + i), w0);
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(c2 + i), w0);
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(c3 + i), w0);
    const __m512i w1 = _mm512_loadu_si512(w + i + 64);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(c0 + i + 64), w1);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(c1 + i + 64), w1);
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(c2 + i + 64), w1);
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(c3 + i + 64), w1);
  }
  if (i + 64 <= dim) {
    const __m512i w0 = _mm512_loadu_si512(w + i);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(c0 + i), w0);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(c1 + i), w0);
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(c2 + i), w0);
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(c3 + i), w0);
    i += 64;
  }
  if (i < dim) {
    const __mmask64 m = (dim - i) >= 64 ? ~__mmask64{0} : ((__mmask64{1} << (dim - i)) - 1);
    const __m512i w0 = _mm512_maskz_loadu_epi8(m, w + i);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_maskz_loadu_epi8(m, c0 + i), w0);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_maskz_loadu_epi8(m, c1 + i), w0);
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_maskz_loadu_epi8(m, c2 + i), w0);
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_maskz_loadu_epi8(m, c3 + i), w0);
  }
  out[0] = _mm512_reduce_add_epi32(acc0);
  out[1] = _mm512_reduce_add_epi32(acc1);
  out[2] = _mm512_reduce_add_epi32(acc2);
  out[3] = _mm512_reduce_add_epi32(acc3);
}

// 4-row batched matvec: loads quantized query codes once per 64 dims and dots against 4 basis rows.
void sq8_int_matvec4_avx512vnni(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                                const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                                std::int32_t out[4]) noexcept {
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  std::size_t i = 0;
  for (; i + 128 <= dim; i += 128) {
    const __m512i c0 = _mm512_loadu_si512(codes + i);
    acc0 = _mm512_dpbusd_epi32(acc0, c0, _mm512_loadu_si512(w0 + i));
    acc1 = _mm512_dpbusd_epi32(acc1, c0, _mm512_loadu_si512(w1 + i));
    acc2 = _mm512_dpbusd_epi32(acc2, c0, _mm512_loadu_si512(w2 + i));
    acc3 = _mm512_dpbusd_epi32(acc3, c0, _mm512_loadu_si512(w3 + i));
    const __m512i c1 = _mm512_loadu_si512(codes + i + 64);
    acc0 = _mm512_dpbusd_epi32(acc0, c1, _mm512_loadu_si512(w0 + i + 64));
    acc1 = _mm512_dpbusd_epi32(acc1, c1, _mm512_loadu_si512(w1 + i + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, c1, _mm512_loadu_si512(w2 + i + 64));
    acc3 = _mm512_dpbusd_epi32(acc3, c1, _mm512_loadu_si512(w3 + i + 64));
  }
  if (i + 64 <= dim) {
    const __m512i c0 = _mm512_loadu_si512(codes + i);
    acc0 = _mm512_dpbusd_epi32(acc0, c0, _mm512_loadu_si512(w0 + i));
    acc1 = _mm512_dpbusd_epi32(acc1, c0, _mm512_loadu_si512(w1 + i));
    acc2 = _mm512_dpbusd_epi32(acc2, c0, _mm512_loadu_si512(w2 + i));
    acc3 = _mm512_dpbusd_epi32(acc3, c0, _mm512_loadu_si512(w3 + i));
    i += 64;
  }
  if (i < dim) {
    const __mmask64 m = (dim - i) >= 64 ? ~__mmask64{0} : ((__mmask64{1} << (dim - i)) - 1);
    const __m512i c0 = _mm512_maskz_loadu_epi8(m, codes + i);
    acc0 = _mm512_dpbusd_epi32(acc0, c0, _mm512_maskz_loadu_epi8(m, w0 + i));
    acc1 = _mm512_dpbusd_epi32(acc1, c0, _mm512_maskz_loadu_epi8(m, w1 + i));
    acc2 = _mm512_dpbusd_epi32(acc2, c0, _mm512_maskz_loadu_epi8(m, w2 + i));
    acc3 = _mm512_dpbusd_epi32(acc3, c0, _mm512_maskz_loadu_epi8(m, w3 + i));
  }
  out[0] = _mm512_reduce_add_epi32(acc0);
  out[1] = _mm512_reduce_add_epi32(acc1);
  out[2] = _mm512_reduce_add_epi32(acc2);
  out[3] = _mm512_reduce_add_epi32(acc3);
}

// 4-bit codes (src/sq4.h), 256 per iteration across four independent accumulators to hide
// vpdpbusd latency: each 64-byte load is two 64-code blocks whose low nibbles hold codes
// 0-31 and 64-95 and high nibbles hold 32-63 and 96-127, so each half of the weights is
// assembled from two 32-byte loads.
std::int32_t sq4_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const __m512i mask = _mm512_set1_epi8(0x0F);
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  const auto half = [](const std::int8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 256 <= dim; i += 256, codes += 128) {
    const __m512i v0 = _mm512_loadu_si512(codes);
    const __m512i v1 = _mm512_loadu_si512(codes + 64);
    const __m512i wl0 = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i)), half(w + i + 64), 1);
    const __m512i wh0 = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i + 32)), half(w + i + 96), 1);
    const __m512i wl1 = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i + 128)), half(w + i + 192), 1);
    const __m512i wh1 = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i + 160)), half(w + i + 224), 1);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_and_si512(v0, mask), wl0);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask), wh0);
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_and_si512(v1, mask), wl1);
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask), wh1);
  }
  if (i + 128 <= dim) {
    const __m512i v = _mm512_loadu_si512(codes);
    const __m512i wl = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i)), half(w + i + 64), 1);
    const __m512i wh = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i + 32)), half(w + i + 96), 1);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_and_si512(v, mask), wl);
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_and_si512(_mm512_srli_epi16(v, 4), mask), wh);
    i += 128;
    codes += 64;
  }
  if (i + 64 <= dim) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    const __m256i m = _mm256_set1_epi8(0x0F);
    const __m512i c = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v, m)),
                                         _mm256_and_si256(_mm256_srli_epi16(v, 4), m), 1);
    acc0 = _mm512_dpbusd_epi32(acc0, c, _mm512_loadu_si512(w + i));
    i += 64;
    codes += 32;
  }
  if (i < dim) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m256i c = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    // Zero-extended (a plain cast leaves the upper half undefined).
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_inserti64x4(_mm512_setzero_si512(), c, 0),
                               _mm512_inserti64x4(_mm512_setzero_si512(), x, 0));
  }
  return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3)));
}

// Same 4-bit dot product with query weights pre-permuted once per query via
// sq4_prepack_weights_avx512(): replaces 8x 256-bit loads + 4x cross-lane shuffles per 256 codes
// with 4 direct 512-bit loads.
std::int32_t sq4_int_dot_avx512vnni_prepacked(const std::int8_t* w, const std::uint8_t* codes,
                                              std::size_t dim) noexcept {
  const __m512i mask = _mm512_set1_epi8(0x0F);
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  std::size_t i = 0;
  for (; i + 256 <= dim; i += 256, codes += 128) {
    const __m512i v0 = _mm512_loadu_si512(codes);
    const __m512i v1 = _mm512_loadu_si512(codes + 64);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_and_si512(v0, mask), _mm512_loadu_si512(w + i));
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask), _mm512_loadu_si512(w + i + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_and_si512(v1, mask), _mm512_loadu_si512(w + i + 128));
    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask), _mm512_loadu_si512(w + i + 192));
  }
  if (i + 128 <= dim) {
    const __m512i v = _mm512_loadu_si512(codes);
    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_and_si512(v, mask), _mm512_loadu_si512(w + i));
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_and_si512(_mm512_srli_epi16(v, 4), mask), _mm512_loadu_si512(w + i + 64));
    i += 128;
    codes += 64;
  }
  if (i + 64 <= dim) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    const __m256i m = _mm256_set1_epi8(0x0F);
    const __m512i c = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v, m)),
                                         _mm256_and_si256(_mm256_srli_epi16(v, 4), m), 1);
    acc0 = _mm512_dpbusd_epi32(acc0, c, _mm512_loadu_si512(w + i));
    i += 64;
    codes += 32;
  }
  if (i < dim) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m256i c = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_inserti64x4(_mm512_setzero_si512(), c, 0),
                               _mm512_inserti64x4(_mm512_setzero_si512(), x, 0));
  }
  return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3)));
}

namespace {
template <bool Prepacked>
inline void sq4_int_dot_x4_avx512vnni_impl(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                           const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                           std::int32_t out[4]) noexcept {
  const __m512i mask = _mm512_set1_epi8(0x0F);
  __m512i al0 = _mm512_setzero_si512();
  __m512i ah0 = _mm512_setzero_si512();
  __m512i al1 = _mm512_setzero_si512();
  __m512i ah1 = _mm512_setzero_si512();
  __m512i al2 = _mm512_setzero_si512();
  __m512i ah2 = _mm512_setzero_si512();
  __m512i al3 = _mm512_setzero_si512();
  __m512i ah3 = _mm512_setzero_si512();
  const auto half = [](const std::int8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  std::size_t off = 0;
  for (; i + 128 <= dim; i += 128, off += 64) {
    __m512i wl, wh;
    if constexpr (Prepacked) {
      wl = _mm512_loadu_si512(w + i);
      wh = _mm512_loadu_si512(w + i + 64);
    } else {
      wl = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i)), half(w + i + 64), 1);
      wh = _mm512_inserti64x4(_mm512_castsi256_si512(half(w + i + 32)), half(w + i + 96), 1);
    }
    const __m512i v0 = _mm512_loadu_si512(c0 + off);
    al0 = _mm512_dpbusd_epi32(al0, _mm512_and_si512(v0, mask), wl);
    ah0 = _mm512_dpbusd_epi32(ah0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask), wh);
    const __m512i v1 = _mm512_loadu_si512(c1 + off);
    al1 = _mm512_dpbusd_epi32(al1, _mm512_and_si512(v1, mask), wl);
    ah1 = _mm512_dpbusd_epi32(ah1, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask), wh);
    const __m512i v2 = _mm512_loadu_si512(c2 + off);
    al2 = _mm512_dpbusd_epi32(al2, _mm512_and_si512(v2, mask), wl);
    ah2 = _mm512_dpbusd_epi32(ah2, _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask), wh);
    const __m512i v3 = _mm512_loadu_si512(c3 + off);
    al3 = _mm512_dpbusd_epi32(al3, _mm512_and_si512(v3, mask), wl);
    ah3 = _mm512_dpbusd_epi32(ah3, _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask), wh);
  }
  if (i + 64 <= dim) {
    const __m256i m = _mm256_set1_epi8(0x0F);
    const __m512i w64 = _mm512_loadu_si512(w + i);
    const auto unpack64 = [&](const std::uint8_t* p) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
      return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v, m)),
                                _mm256_and_si256(_mm256_srli_epi16(v, 4), m), 1);
    };
    al0 = _mm512_dpbusd_epi32(al0, unpack64(c0 + off), w64);
    al1 = _mm512_dpbusd_epi32(al1, unpack64(c1 + off), w64);
    al2 = _mm512_dpbusd_epi32(al2, unpack64(c2 + off), w64);
    al3 = _mm512_dpbusd_epi32(al3, unpack64(c3 + off), w64);
    i += 64;
    off += 32;
  }
  if (i < dim) {
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m512i w32 = _mm512_inserti64x4(_mm512_setzero_si512(), half(w + i), 0);
    const auto unpack32 = [&](const std::uint8_t* p) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
      const __m256i c = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
      return _mm512_inserti64x4(_mm512_setzero_si512(), c, 0);
    };
    ah0 = _mm512_dpbusd_epi32(ah0, unpack32(c0 + off), w32);
    ah1 = _mm512_dpbusd_epi32(ah1, unpack32(c1 + off), w32);
    ah2 = _mm512_dpbusd_epi32(ah2, unpack32(c2 + off), w32);
    ah3 = _mm512_dpbusd_epi32(ah3, unpack32(c3 + off), w32);
  }
  out[0] = _mm512_reduce_add_epi32(_mm512_add_epi32(al0, ah0));
  out[1] = _mm512_reduce_add_epi32(_mm512_add_epi32(al1, ah1));
  out[2] = _mm512_reduce_add_epi32(_mm512_add_epi32(al2, ah2));
  out[3] = _mm512_reduce_add_epi32(_mm512_add_epi32(al3, ah3));
}
}  // namespace

void sq4_int_dot_x4_avx512vnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                               const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                               std::int32_t out[4]) noexcept {
  sq4_int_dot_x4_avx512vnni_impl<false>(w, c0, c1, c2, c3, dim, out);
}

void sq4_int_dot_x4_avx512vnni_prepacked(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                         std::int32_t out[4]) noexcept {
  sq4_int_dot_x4_avx512vnni_impl<true>(w, c0, c1, c2, c3, dim, out);
}

}  // namespace epzero::kernels

#endif
