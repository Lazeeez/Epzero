#include <bit>

#include "half.h"
#include "kernels.h"

namespace epzero::kernels {

// Deliberately plain loops: without -ffast-math the compiler cannot reorder the float
// reduction, so this stays a true scalar baseline for the SIMD speedup measurements.

float l2_scalar(const float* a, const float* b, std::size_t dim) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    const float d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

float ip_scalar(const float* a, const float* b, std::size_t dim) noexcept {
  float dot = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    dot += a[i] * b[i];
  }
  return 1.0f - dot;
}

void l2_x4_scalar(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept {
  out[0] = l2_scalar(q, b0, dim);
  out[1] = l2_scalar(q, b1, dim);
  out[2] = l2_scalar(q, b2, dim);
  out[3] = l2_scalar(q, b3, dim);
}

void ip_x4_scalar(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept {
  out[0] = ip_scalar(q, b0, dim);
  out[1] = ip_scalar(q, b1, dim);
  out[2] = ip_scalar(q, b2, dim);
  out[3] = ip_scalar(q, b3, dim);
}

float sq8_dot_scalar(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  float dot = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    dot += w[i] * static_cast<float>(codes[i]);
  }
  return dot;
}

std::int32_t sq8_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  std::int32_t dot = 0;
  for (std::size_t i = 0; i < dim; ++i) dot += static_cast<std::int32_t>(w[i]) * codes[i];
  return dot;
}

void sq8_int_dot_x4_scalar(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                           const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                           std::int32_t out[4]) noexcept {
  out[0] = sq8_int_dot_scalar(w, c0, dim);
  out[1] = sq8_int_dot_scalar(w, c1, dim);
  out[2] = sq8_int_dot_scalar(w, c2, dim);
  out[3] = sq8_int_dot_scalar(w, c3, dim);
}

void sq8_int_matvec4_scalar(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                            const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                            std::int32_t out[4]) noexcept {
  out[0] = sq8_int_dot_scalar(w0, codes, dim);
  out[1] = sq8_int_dot_scalar(w1, codes, dim);
  out[2] = sq8_int_dot_scalar(w2, codes, dim);
  out[3] = sq8_int_dot_scalar(w3, codes, dim);
}

// The packed layout of src/sq4.h, block by block; `dim` is a multiple of 32.
std::int32_t sq4_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  std::int32_t dot = 0;
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64, codes += 32) {
    for (std::size_t b = 0; b < 32; ++b) {
      dot += static_cast<std::int32_t>(w[i + b]) * (codes[b] & 0x0F) + static_cast<std::int32_t>(w[i + 32 + b]) * (codes[b] >> 4);
    }
  }
  if (i < dim) {
    for (std::size_t b = 0; b < 16; ++b) {
      dot += static_cast<std::int32_t>(w[i + b]) * (codes[b] & 0x0F) + static_cast<std::int32_t>(w[i + 16 + b]) * (codes[b] >> 4);
    }
  }
  return dot;
}

void sq4_int_dot_x4_scalar(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                           const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                           std::int32_t out[4]) noexcept {
  out[0] = sq4_int_dot_scalar(w, c0, dim);
  out[1] = sq4_int_dot_scalar(w, c1, dim);
  out[2] = sq4_int_dot_scalar(w, c2, dim);
  out[3] = sq4_int_dot_scalar(w, c3, dim);
}

// Portable popcount: one instruction on ARM64 (CNT) and WebAssembly (i64.popcnt); on baseline
// x86-64 a short bit-twiddling sequence (the AVX2 build uses POPCNT, see distance_avx2.cpp).
std::uint32_t rabitq_ip_scalar(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept {
  std::uint32_t sum = 0;
  for (std::uint32_t j = 0; j < 4; ++j) {
    std::uint32_t count = 0;
    for (std::size_t w = 0; w < words; ++w) count += static_cast<std::uint32_t>(std::popcount(bits[w] & planes[j * words + w]));
    sum += count << j;
  }
  return sum;
}

void half_to_float_scalar(const std::uint16_t* in, float* out, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) out[i] = half::to_float(in[i]);
}

void float_to_half_scalar(const float* in, std::uint16_t* out, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) out[i] = half::from_float(in[i]);
}

float l2_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    const float d = a[i] - half::to_float(b[i]);
    sum += d * d;
  }
  return sum;
}

float ip_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  float dot = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) dot += a[i] * half::to_float(b[i]);
  return 1.0f - dot;
}

void l2_half_x4_scalar(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  out[0] = l2_half_scalar(q, b0, dim);
  out[1] = l2_half_scalar(q, b1, dim);
  out[2] = l2_half_scalar(q, b2, dim);
  out[3] = l2_half_scalar(q, b3, dim);
}

void ip_half_x4_scalar(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  out[0] = ip_half_scalar(q, b0, dim);
  out[1] = ip_half_scalar(q, b1, dim);
  out[2] = ip_half_scalar(q, b2, dim);
  out[3] = ip_half_scalar(q, b3, dim);
}

}  // namespace epzero::kernels
