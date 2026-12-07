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
void l2_x4_scalar(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept;
void ip_x4_scalar(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept;
float sq8_dot_scalar(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
// Integer SQ8 kernels return sum_i w[i] * codes[i], with |w[i]| <= kSq8IntWeightMax.
std::int32_t sq8_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq8_int_dot_x4_scalar(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                           const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                           std::int32_t out[4]) noexcept;
void sq8_int_matvec4_scalar(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                            const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                            std::int32_t out[4]) noexcept;
// 4-bit kernels: the same sum over codes packed as in src/sq4.h, `dim` a multiple of 32, |w[i]| <= 127.
std::int32_t sq4_int_dot_scalar(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq4_int_dot_x4_scalar(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                           const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                           std::int32_t out[4]) noexcept;
std::uint32_t rabitq_ip_scalar(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept;
// A float query against a vector stored as IEEE half floats: L2 squared, or 1 - dot.
float l2_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_scalar(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void l2_half_x4_scalar(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void ip_half_x4_scalar(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
// Widens `n` IEEE half floats to floats, and narrows `n` floats to IEEE half floats.
void half_to_float_scalar(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_scalar(const float* in, std::uint16_t* out, std::size_t n) noexcept;

#if defined(__x86_64__) || defined(_M_X64)
float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float ip_avx2(const float* a, const float* b, std::size_t dim) noexcept;
void l2_x4_avx2(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept;
void ip_x4_avx2(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept;
float sq8_dot_avx2(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::uint32_t rabitq_ip_popcnt(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept;
float l2_avx512(const float* a, const float* b, std::size_t dim) noexcept;
float ip_avx512(const float* a, const float* b, std::size_t dim) noexcept;
void l2_x4_avx512(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept;
void ip_x4_avx512(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                  std::size_t dim, float out[4]) noexcept;
float sq8_dot_avx512(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq8_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq8_int_dot_x4_avx2(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept;
void sq8_int_matvec4_avx2(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                          const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                          std::int32_t out[4]) noexcept;
std::int32_t sq8_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq8_int_dot_x4_avxvnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                            const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                            std::int32_t out[4]) noexcept;
void sq8_int_matvec4_avxvnni(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                             const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                             std::int32_t out[4]) noexcept;
std::int32_t sq8_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq8_int_dot_x4_avx512vnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                               const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                               std::int32_t out[4]) noexcept;
void sq8_int_matvec4_avx512vnni(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                                const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                                std::int32_t out[4]) noexcept;
std::int32_t sq4_int_dot_avx2(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq4_int_dot_x4_avx2(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept;
std::int32_t sq4_int_dot_avxvnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq4_int_dot_x4_avxvnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                            const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                            std::int32_t out[4]) noexcept;
std::int32_t sq4_int_dot_avx512vnni(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
std::int32_t sq4_int_dot_avx512vnni_prepacked(const std::int8_t* w, const std::uint8_t* codes,
                                              std::size_t dim) noexcept;
void sq4_int_dot_x4_avx512vnni(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                               const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                               std::int32_t out[4]) noexcept;
void sq4_int_dot_x4_avx512vnni_prepacked(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                         std::int32_t out[4]) noexcept;
float l2_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_f16c(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void l2_half_x4_f16c(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void ip_half_x4_f16c(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void half_to_float_f16c(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_f16c(const float* in, std::uint16_t* out, std::size_t n) noexcept;
float l2_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_avx512(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void l2_half_x4_avx512(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void ip_half_x4_avx512(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                       const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void half_to_float_avx512(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_avx512(const float* in, std::uint16_t* out, std::size_t n) noexcept;
#endif

#if defined(__aarch64__)
float l2_neon(const float* a, const float* b, std::size_t dim) noexcept;
float ip_neon(const float* a, const float* b, std::size_t dim) noexcept;
void l2_x4_neon(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept;
void ip_x4_neon(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept;
float sq8_dot_neon(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
float l2_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
float ip_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept;
void l2_half_x4_neon(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void ip_half_x4_neon(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept;
void half_to_float_neon(const std::uint16_t* in, float* out, std::size_t n) noexcept;
void float_to_half_neon(const float* in, std::uint16_t* out, std::size_t n) noexcept;
std::int32_t sq4_int_dot_neon(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq4_int_dot_x4_neon(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept;
std::int32_t sq4_int_dot_neon_dotprod(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq4_int_dot_x4_neon_dotprod(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                 const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                 std::int32_t out[4]) noexcept;
std::int32_t sq8_int_dot_neon_dotprod(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
void sq8_int_dot_x4_neon_dotprod(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                 const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                 std::int32_t out[4]) noexcept;
void sq8_int_matvec4_neon_dotprod(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                                  const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                                  std::int32_t out[4]) noexcept;
#endif

#if defined(__wasm_simd128__)
float l2_wasm(const float* a, const float* b, std::size_t dim) noexcept;
float ip_wasm(const float* a, const float* b, std::size_t dim) noexcept;
float sq8_dot_wasm(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
#endif

}  // namespace epzero::kernels
