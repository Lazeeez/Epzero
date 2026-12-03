#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace epzero {

enum class Metric {
  L2,            // squared Euclidean distance
  InnerProduct,  // 1 - dot(a, b)
  Cosine,        // vectors are normalized on insert/query, then scored as InnerProduct
};

enum class SimdLevel { Scalar, AVX2, AVX512, NEON, WasmSimd128 };

// All kernels return a distance where smaller means closer.
using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim) noexcept;

std::string_view to_string(Metric metric) noexcept;
std::string_view to_string(SimdLevel level) noexcept;

// True if the kernel for `level` was compiled in and the running CPU supports it.
bool simd_level_supported(SimdLevel level) noexcept;

// Best supported level, detected once per process. Setting EPZERO_SIMD=scalar|avx2|avx512|neon|wasm
// forces a specific (supported) level, which is how the benchmarks measure SIMD speedups.
SimdLevel active_simd_level() noexcept;

// The running CPU's model name ("" if unknown) and the active SIMD level, e.g. "AMD EPYC 7513 32-Core
// Processor/avx2": what machine-specific settings, such as prefetching, were measured on.
std::string machine_name();

// Returns nullptr if `level` is not supported on this machine.
DistanceFn get_distance_fn(Metric metric, SimdLevel level) noexcept;
DistanceFn get_distance_fn(Metric metric) noexcept;

// A float query against a vector stored as IEEE half floats (HnswParams::half_vectors): the metric's
// distance as get_distance_fn computes it. Always available (a scalar fallback); F16C or NEON where
// the CPU has them.
using HalfDistanceFn = float (*)(const float* query, const std::uint16_t* v, std::size_t dim) noexcept;
HalfDistanceFn get_half_distance_fn(Metric metric, SimdLevel level) noexcept;
// Widens `n` half floats to floats (AVX-512, F16C or NEON where present, exact scalar code otherwise).
using HalfToFloatFn = void (*)(const std::uint16_t* in, float* out, std::size_t n) noexcept;
HalfToFloatFn get_half_to_float_fn(SimdLevel level) noexcept;
// Narrows `n` floats to IEEE half floats with round-to-nearest-even (AVX-512, F16C or NEON where present).
using FloatToHalfFn = void (*)(const float* in, std::uint16_t* out, std::size_t n) noexcept;
FloatToHalfFn get_float_to_half_fn(SimdLevel level) noexcept;

// Asymmetric-distance kernel for 8-bit scalar quantization: returns sum_i w[i] * codes[i].
// The quantizer folds its per-dimension scales and offsets into `w` once per query, so scoring a
// node reads only `dim` bytes. Returns nullptr if `level` is not supported.
using Sq8DotFn = float (*)(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept;
Sq8DotFn get_sq8_dot_fn(SimdLevel level) noexcept;

// The same dot product in integers: int8 weights (|w| <= kSq8IntWeightMax) against the uint8
// codes. The quantizer rounds its folded per-query weights to int8 once per query, and each node
// then costs one integer multiply-add per byte: on CPUs with VNNI one instruction covers 64 (AVX-512)
// or 32 (AVX) dimensions, against about ten instructions per 32 for the float kernel. The bound keeps
// the AVX2 kernel's 16-bit pair sums (2 x 255 x 63) from saturating, so every kernel agrees exactly.
inline constexpr int kSq8IntWeightMax = 63;
using Sq8IntDotFn = std::int32_t (*)(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept;
// The fastest integer kernel for `level` on this CPU (VNNI when present), or nullptr where there is
// none faster than the float kernel (NEON, WebAssembly) or `level` is unsupported.
// `dim`, when known, lets the first AVX-512 Xeons use their AVX-512 kernel where it's fast: on
// whole 64-byte blocks (see distance.cpp).
Sq8IntDotFn get_sq8_int_dot_fn(SimdLevel level, std::size_t dim = 0) noexcept;
// Every integer kernel this CPU can run, by name (for tests and benchmarks).
std::vector<std::pair<std::string_view, Sq8IntDotFn>> sq8_int_dot_variants();

// 4-bit codes (HnswParams::code_bits = 4): the same integer dot product against codes packed two to a byte
// (src/sq4.h), with `dim` padded to a multiple of 32. Codes are at most 15, so weights may use the
// whole int8 range (2 x 15 x 127 stays inside the AVX2 kernel's 16-bit pair sums). Always available: a
// scalar kernel where the CPU has no faster one, as 4-bit codes have no float path.
inline constexpr int kSq4IntWeightMax = 127;
Sq8IntDotFn get_sq4_int_dot_fn(SimdLevel level, std::size_t dim = 0) noexcept;
std::vector<std::pair<std::string_view, Sq8IntDotFn>> sq4_int_dot_variants();

// RaBitQ kernel: sum over j < 4 of 2^j * popcount(bits & planes[j]), with `planes` the four bit
// planes of a 4-bit query (`words` 64-bit words each). See src/rabitq.h.
using RabitqIpFn = std::uint32_t (*)(const std::uint64_t* bits, const std::uint64_t* planes, std::size_t words) noexcept;
RabitqIpFn get_rabitq_ip_fn(SimdLevel level) noexcept;

// Scales `v` to unit length in place. Zero vectors are left unchanged.
void normalize(float* v, std::size_t dim) noexcept;

}  // namespace epzero
