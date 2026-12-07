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

void sq8_int_dot_x4_avxvnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                            const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                            std::int32_t out[4]) noexcept {
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i wv = load(w + i);
    acc0 = _mm256_dpbusd_avx_epi32(acc0, load(c0 + i), wv);
    acc1 = _mm256_dpbusd_avx_epi32(acc1, load(c1 + i), wv);
    acc2 = _mm256_dpbusd_avx_epi32(acc2, load(c2 + i), wv);
    acc3 = _mm256_dpbusd_avx_epi32(acc3, load(c3 + i), wv);
  }
  __m128i t0 = _mm_setzero_si128();
  __m128i t1 = _mm_setzero_si128();
  __m128i t2 = _mm_setzero_si128();
  __m128i t3 = _mm_setzero_si128();
  if (i + 16 <= dim) {
    const __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    t0 = _mm_dpbusd_avx_epi32(t0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + i)), wv);
    t1 = _mm_dpbusd_avx_epi32(t1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i)), wv);
    t2 = _mm_dpbusd_avx_epi32(t2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i)), wv);
    t3 = _mm_dpbusd_avx_epi32(t3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3 + i)), wv);
    i += 16;
  }
  if (i + 8 <= dim) {
    const __m128i wv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + i));
    t0 = _mm_dpbusd_avx_epi32(t0, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + i)), wv);
    t1 = _mm_dpbusd_avx_epi32(t1, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i)), wv);
    t2 = _mm_dpbusd_avx_epi32(t2, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i)), wv);
    t3 = _mm_dpbusd_avx_epi32(t3, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c3 + i)), wv);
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
    t0 = _mm_dpbusd_avx_epi32(t0, _mm_cvtsi32_si128(v0), wv);
    t1 = _mm_dpbusd_avx_epi32(t1, _mm_cvtsi32_si128(v1), wv);
    t2 = _mm_dpbusd_avx_epi32(t2, _mm_cvtsi32_si128(v2), wv);
    t3 = _mm_dpbusd_avx_epi32(t3, _mm_cvtsi32_si128(v3), wv);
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

void sq8_int_matvec4_avxvnni(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                             const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                             std::int32_t out[4]) noexcept {
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i cv = load(codes + i);
    acc0 = _mm256_dpbusd_avx_epi32(acc0, cv, load(w0 + i));
    acc1 = _mm256_dpbusd_avx_epi32(acc1, cv, load(w1 + i));
    acc2 = _mm256_dpbusd_avx_epi32(acc2, cv, load(w2 + i));
    acc3 = _mm256_dpbusd_avx_epi32(acc3, cv, load(w3 + i));
  }
  __m128i t0 = _mm_setzero_si128();
  __m128i t1 = _mm_setzero_si128();
  __m128i t2 = _mm_setzero_si128();
  __m128i t3 = _mm_setzero_si128();
  if (i + 16 <= dim) {
    const __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i));
    t0 = _mm_dpbusd_avx_epi32(t0, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i)));
    t1 = _mm_dpbusd_avx_epi32(t1, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i)));
    t2 = _mm_dpbusd_avx_epi32(t2, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + i)));
    t3 = _mm_dpbusd_avx_epi32(t3, cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + i)));
    i += 16;
  }
  if (i + 8 <= dim) {
    const __m128i cv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
    t0 = _mm_dpbusd_avx_epi32(t0, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + i)));
    t1 = _mm_dpbusd_avx_epi32(t1, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + i)));
    t2 = _mm_dpbusd_avx_epi32(t2, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2 + i)));
    t3 = _mm_dpbusd_avx_epi32(t3, cv, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w3 + i)));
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
    t0 = _mm_dpbusd_avx_epi32(t0, cv, _mm_cvtsi32_si128(x0));
    t1 = _mm_dpbusd_avx_epi32(t1, cv, _mm_cvtsi32_si128(x1));
    t2 = _mm_dpbusd_avx_epi32(t2, cv, _mm_cvtsi32_si128(x2));
    t3 = _mm_dpbusd_avx_epi32(t3, cv, _mm_cvtsi32_si128(x3));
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

void sq4_int_dot_x4_avxvnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                            const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                            std::int32_t out[4]) noexcept {
  const __m256i mask = _mm256_set1_epi8(0x0F);
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  const auto load = [](const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); };
  const auto step = [&](__m256i& acc, const std::uint8_t* p, __m256i wl, __m256i wh) {
    const __m256i v = load(p);
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(v, mask), wl);
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask), wh);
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
    const __m128i wl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16));
    const auto tail32 = [&](const std::uint8_t* p) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
      __m128i acc = _mm_dpbusd_avx_epi32(_mm_setzero_si128(), _mm_and_si128(v, m), wl);
      return _mm_dpbusd_avx_epi32(acc, _mm_and_si128(_mm_srli_epi16(v, 4), m), wh);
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
