#pragma once

// RaBitQ (Gao and Long, SIGMOD 2024) and Extended 4-bit RaBitQ:
// 1-bit and 4-bit randomized Walsh-Hadamard quantization with unbiased distance estimators,
// supporting both exact-rerank (`keep_vectors = true`) and zero-rerank compressed-only
// (`keep_vectors = false`) modes.
//
// P is three rounds of (random signs, fast Walsh-Hadamard transform): orthogonal, O(D log D),
// zero-padded to D = padded_dim(dim). Purely data-independent (no covariance training required).
//
// - 1-bit mode (`code_bits != 4`): stores D/8 bytes of signs + 16-byte Factors (~30x compression).
//   Uses 4-bit-plane AND+POPCNT dot products (`rabitq_ip_`) and bounded error filtering when full
//   vectors are kept.
// - 4-bit Extended mode (`code_bits == 4`): quantizes the rotated unit vector into 16 levels per
//   coordinate (D/2 bytes packed 2-per-byte via sq4.h) + 16-byte Factors4 (~7.5x compression).
//   Evaluates inner products directly with Epzero's 4-way SIMD integer 4-bit kernels (AVX-512 VNNI
//   / AVX-VNNI / AVX2 / NEON SDOT), reaching >0.95-0.99 recall even with keep_vectors = false.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "epzero/distance.h"
#include "sq4.h"

namespace epzero::rabitq {

// Per-vector numbers stored beside the 1-bit codes (16 bytes).
struct Factors {
  float norm;   // |o_r - c|
  float ip_ob;  // <ō, o>
  float dot_c;  // <o_r, c> (for inner product and cosine)
  float ones;   // popcount(b)
};

// Per-vector numbers stored beside the 4-bit codes (16 bytes, same size as Factors).
struct Factors4 {
  float norm;   // |o_r - c|
  float lo;     // min rotated unit coordinate
  float delta;  // (hi - lo) / 15
  float dot_c;  // <o_r, c>
};

static_assert(sizeof(Factors) == 16);
static_assert(sizeof(Factors4) == 16);

inline std::size_t padded_dim(std::size_t dim) noexcept { return std::max<std::size_t>(64, std::bit_ceil(dim)); }
inline std::size_t words(std::size_t padded) noexcept { return padded / 64; }

// Three rounds of D random signs, from the index's seed.
inline std::vector<std::int8_t> random_signs(std::size_t padded, std::uint64_t seed) {
  std::mt19937_64 rng(seed ^ 0x52614269745121ull);
  std::vector<std::int8_t> signs(3 * padded);
  for (auto& s : signs) s = (rng() & 1) ? 1 : -1;
  return signs;
}

inline void fwht_inplace(float* x, std::size_t padded) noexcept {
  for (std::size_t len = 1; len < padded; len <<= 1) {
    for (std::size_t i = 0; i < padded; i += len << 1) {
      for (std::size_t j = i; j < i + len; ++j) {
        const float a = x[j];
        const float b = x[j + len];
        x[j] = a + b;
        x[j + len] = a - b;
      }
    }
  }
}

// In place: x <- P x for P = H S3 H S2 H S1 / D^(3/2), H the (unnormalized) Walsh-Hadamard matrix.
inline void rotate(float* x, std::size_t padded, const std::int8_t* signs) noexcept {
  const float scale = 1.0f / std::sqrt(static_cast<float>(padded));
  for (int round = 0; round < 3; ++round) {
    const std::int8_t* s = signs + round * padded;
    for (std::size_t i = 0; i < padded; ++i) x[i] *= s[i];
    fwht_inplace(x, padded);
    for (std::size_t i = 0; i < padded; ++i) x[i] *= scale;
  }
}

// In place: x <- P^T x for P^T = S1 H S2 H S3 H / D^(3/2) (exact inverse of rotate).
inline void inverse_rotate(float* x, std::size_t padded, const std::int8_t* signs) noexcept {
  const float scale = 1.0f / std::sqrt(static_cast<float>(padded));
  for (int round = 2; round >= 0; --round) {
    fwht_inplace(x, padded);
    const std::int8_t* s = signs + round * padded;
    for (std::size_t i = 0; i < padded; ++i) x[i] *= scale * s[i];
  }
}

// 1-bit encode: encodes v (dim floats) into `bits` (words(padded) words) and its factors.
inline void encode(const float* v, std::size_t dim, const float* center, const std::int8_t* signs, std::size_t padded,
                   std::uint64_t* bits, Factors& f, float* scratch) noexcept {
  float norm_sq = 0.0f;
  float dot_c = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    const float d = v[i] - center[i];
    scratch[i] = d;
    norm_sq += d * d;
    dot_c += v[i] * center[i];
  }
  std::fill(scratch + dim, scratch + padded, 0.0f);
  const float norm = std::sqrt(norm_sq);
  const float inv = norm > 0.0f ? 1.0f / norm : 0.0f;
  for (std::size_t i = 0; i < dim; ++i) scratch[i] *= inv;
  rotate(scratch, padded, signs);
  std::fill(bits, bits + words(padded), 0);
  float abs_sum = 0.0f;
  std::uint32_t ones = 0;
  for (std::size_t i = 0; i < padded; ++i) {
    abs_sum += std::fabs(scratch[i]);
    if (scratch[i] > 0.0f) {
      bits[i / 64] |= std::uint64_t{1} << (i % 64);
      ++ones;
    }
  }
  const float ip_ob = abs_sum / std::sqrt(static_cast<float>(padded));
  f = {norm, ip_ob > 1e-6f ? ip_ob : 1.0f, dot_c, static_cast<float>(ones)};
}

// 1-bit decode: reconstructs approximate vector in R^dim for get_vector() / keep_vectors=false builds.
inline void decode1(const std::uint64_t* bits, const Factors& f, const float* center, const std::int8_t* signs,
                    std::size_t dim, std::size_t padded, float* out, float* scratch) noexcept {
  const float unit = 1.0f / (std::sqrt(static_cast<float>(padded)) * (f.ip_ob > 1e-6f ? f.ip_ob : 1.0f));
  for (std::size_t i = 0; i < padded; ++i) {
    const bool b = ((bits[i >> 6] >> (i & 63)) & 1ull) != 0;
    scratch[i] = b ? unit : -unit;
  }
  inverse_rotate(scratch, padded, signs);
  for (std::size_t i = 0; i < dim; ++i) out[i] = center[i] + f.norm * scratch[i];
}

// 4-bit Extended RaBitQ encode: encodes v (dim floats) into packed sq4 codes (`sq4::bytes(padded)` bytes)
// and Factors4. `scratch` holds `padded` floats, `u8_scratch` holds `padded` bytes.
inline void encode4(const float* v, std::size_t dim, const float* center, const std::int8_t* signs, std::size_t padded,
                    std::uint8_t* packed_codes, Factors4& f, float* scratch, std::uint8_t* u8_scratch) noexcept {
  float norm_sq = 0.0f;
  float dot_c = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    const float d = v[i] - center[i];
    scratch[i] = d;
    norm_sq += d * d;
    dot_c += v[i] * center[i];
  }
  std::fill(scratch + dim, scratch + padded, 0.0f);
  const float norm = std::sqrt(norm_sq);
  const float inv = norm > 0.0f ? 1.0f / norm : 0.0f;
  for (std::size_t i = 0; i < dim; ++i) scratch[i] *= inv;
  rotate(scratch, padded, signs);

  float lo = scratch[0];
  float hi = scratch[0];
  for (std::size_t i = 1; i < padded; ++i) {
    if (scratch[i] < lo) lo = scratch[i];
    if (scratch[i] > hi) hi = scratch[i];
  }
  const float range = hi - lo;
  const float delta = range > 1e-12f ? range / 15.0f : 0.0f;
  const float inv_delta = delta > 0.0f ? 1.0f / delta : 0.0f;
  for (std::size_t i = 0; i < padded; ++i) {
    const float q = delta > 0.0f ? std::nearbyint((scratch[i] - lo) * inv_delta) : 0.0f;
    u8_scratch[i] = static_cast<std::uint8_t>(std::clamp(q, 0.0f, 15.0f));
  }
  sq4::pack(u8_scratch, padded, packed_codes);
  f = {norm, lo, delta, dot_c};
}

// 4-bit Extended RaBitQ decode: reconstructs approximate vector in R^dim.
inline void decode4(const std::uint8_t* packed_codes, const Factors4& f, const float* center, const std::int8_t* signs,
                    std::size_t dim, std::size_t padded, float* out, float* scratch) noexcept {
  for (std::size_t i = 0; i < padded; ++i) {
    scratch[i] = f.lo + static_cast<float>(sq4::get(packed_codes, i, padded)) * f.delta;
  }
  inverse_rotate(scratch, padded, signs);
  for (std::size_t i = 0; i < dim; ++i) out[i] = center[i] + f.norm * scratch[i];
}

// A 1-bit query, prepared once per search.
struct Query {
  std::vector<std::uint64_t> planes;  // 4 bit planes of q_u, words(padded) words each
  float low = 0.0f;                   // q'_i ≈ low + delta * q_u_i
  float delta = 1.0f;
  float sum = 0.0f;                   // sum_i q'_i
  float norm = 0.0f;                  // |q_r - c|
  float dot_c = 0.0f;                 // <q_r, c>
  float inv_sqrt_d = 1.0f;
};

// A 4-bit Extended RaBitQ query, prepared once per search for integer SIMD sq4 kernels.
struct Query4 {
  std::vector<std::int8_t> iw;  // padded int8 weights in [-127, 127], optionally AVX-512 prepacked
  float w_scale = 0.0f;         // q'_i ≈ w_scale * iw[i]
  float sum = 0.0f;             // sum_i q'_i
  float norm = 0.0f;            // |q_r - c|
  float dot_c = 0.0f;           // <q_r, c>
};

inline void prepare(const float* q, std::size_t dim, const float* center, const std::int8_t* signs, std::size_t padded,
                    Query& out) {
  std::vector<float> x(padded, 0.0f);
  float norm_sq = 0.0f;
  out.dot_c = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    x[i] = q[i] - center[i];
    norm_sq += x[i] * x[i];
    out.dot_c += q[i] * center[i];
  }
  out.norm = std::sqrt(norm_sq);
  const float inv = out.norm > 0.0f ? 1.0f / out.norm : 0.0f;
  for (std::size_t i = 0; i < dim; ++i) x[i] *= inv;
  rotate(x.data(), padded, signs);
  const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
  out.low = *lo;
  out.delta = *hi > *lo ? (*hi - *lo) / 15.0f : 1.0f;
  out.sum = 0.0f;
  const std::size_t w = words(padded);
  out.planes.assign(4 * w, 0);
  for (std::size_t i = 0; i < padded; ++i) {
    out.sum += x[i];
    const auto code = static_cast<std::uint32_t>(std::lround((x[i] - out.low) / out.delta));
    for (std::uint32_t j = 0; j < 4; ++j) {
      if (code >> j & 1) out.planes[j * w + i / 64] |= std::uint64_t{1} << (i % 64);
    }
  }
  out.inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(padded));
}

inline void prepare4(const float* q, std::size_t dim, const float* center, const std::int8_t* signs, std::size_t padded,
                     bool prepack_avx512, Query4& out) {
  std::vector<float> x(padded, 0.0f);
  float norm_sq = 0.0f;
  out.dot_c = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    x[i] = q[i] - center[i];
    norm_sq += x[i] * x[i];
    out.dot_c += q[i] * center[i];
  }
  out.norm = std::sqrt(norm_sq);
  const float inv = out.norm > 0.0f ? 1.0f / out.norm : 0.0f;
  for (std::size_t i = 0; i < dim; ++i) x[i] *= inv;
  rotate(x.data(), padded, signs);

  float max_abs = 0.0f;
  out.sum = 0.0f;
  for (std::size_t i = 0; i < padded; ++i) {
    out.sum += x[i];
    max_abs = std::max(max_abs, std::fabs(x[i]));
  }
  out.w_scale = max_abs > 0.0f ? max_abs / static_cast<float>(kSq4IntWeightMax) : 0.0f;
  const float inv_w = out.w_scale > 0.0f ? 1.0f / out.w_scale : 0.0f;
  out.iw.resize(padded);
  for (std::size_t i = 0; i < padded; ++i) {
    const int w = std::clamp(static_cast<int>(std::lround(x[i] * inv_w)), -kSq4IntWeightMax, kSq4IntWeightMax);
    out.iw[i] = static_cast<std::int8_t>(w);
  }
  if (prepack_avx512) sq4_prepack_weights_avx512(out.iw.data(), padded);
}

// 1-bit estimate of <o, q> for unit o and q, from <b, q_u>.
inline float estimate(const Query& q, std::uint32_t ip_bqu, const Factors& f) noexcept {
  const float ip_bq = q.delta * static_cast<float>(ip_bqu) + q.low * f.ones;
  const float ip_obq = (2.0f * ip_bq - q.sum) * q.inv_sqrt_d;
  return ip_obq / f.ip_ob;
}

// 4-bit estimate of <o, q> for unit o and q, from sq4_dot(q.iw, codes).
inline float estimate4(const Query4& q, std::int32_t ip_wu, const Factors4& f) noexcept {
  return f.lo * q.sum + f.delta * q.w_scale * static_cast<float>(ip_wu);
}

// 1-bit probabilistic error bound on |<o, q> - estimate|, in units of <o, q> (Theorem 3.2 in Gao & Long).
inline float error_bound(const Factors& f, std::size_t padded) noexcept {
  const float s = std::max(0.0f, 1.0f - f.ip_ob * f.ip_ob);
  return 1.9f * std::sqrt(s / static_cast<float>(padded - 1)) / f.ip_ob;
}

}  // namespace epzero::rabitq
