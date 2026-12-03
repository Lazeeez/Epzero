#pragma once

// Per-ISA distance kernels. Each ISA lives in its own translation unit compiled with only
// that ISA's flags, so no AVX instruction can leak into code that runs before dispatch.

#include <cstddef>
#include <cstdint>

namespace epzero::kernels {

// Float kernels: L2 returns the squared distance, IP returns 1 - dot.
// SQ8 kernels return sum_i w[i] * codes[i]: the core of asymmetric distance against uint8 codes.

float l2_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float ip_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_scalar(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
// Integer SQ8 kernels return sum_i w[i] * codes[i], with |w[i]| <= kSq8IntWeightMax.
std::int32_t sq8_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
// 4-bit kernels: the same sum over codes packed as in src/sq4.h, `dim` a multiple of 32, |w[i]| <= 127.
std::int32_t sq4_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::uint32_t rabitq_ip_scalar(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept;
// A float query against a vector stored as IEEE half floats: L2 squared, or 1 - dot.
float l2_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
// Widens `n` IEEE half floats to floats, and narrows `n` floats to IEEE half floats.
void half_to_float_scalar(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_scalar(const float* in, std::uint16_t* out, std::size_t n) noexcept;

#if defined(__x86_64__) || defined(_M_X64)
float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float ip_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_avx2(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::uint32_t rabitq_ip_popcnt(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept;
float l2_avx512(const float* a, const float* b, std::size_t dim) noexcept;
float ip_avx512(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_avx512(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq8_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq8_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq8_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq4_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq4_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq4_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
float l2_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void half_to_float_f16c(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_f16c(const float* in, std::uint16_t* out, std::size_t n) noexcept;
float l2_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void half_to_float_avx512(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_avx512(const float* in, std::uint16_t* out, std::size_t n) noexcept;
#endif

#if defined(__aarch64__)
float l2_neon(const float* a, const float* b, std::size_t dim) noexcept;
float ip_neon(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_neon(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
float l2_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void half_to_float_neon(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_neon(const float* in, std::uint16_t* out, std::size_t n) noexcept;
std::int32_t sq4_int_dot_neon(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
#endif

#if defined(__wasm_simd128__)
float l2_wasm(const float* a, const float* b, std::size_t dim) noexcept;
float ip_wasm(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_wasm(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
#endif

}  // namespace epzero::kernels
