// Microbenchmark: nanoseconds per distance call for each SIMD level the CPU supports.
// The working set is small enough to stay in L1, so this isolates arithmetic throughput from
// memory latency (bench_recall measures the end-to-end effect).

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/sq4.h"
#include "epzero/distance.h"

using namespace epzero;

namespace {

double ns_per_call(DistanceFn fn, const std::vector<float>& data, std::size_t dim, std::size_t rows) {
  constexpr std::size_t kCalls = 2'000'000;
  volatile float sink = 0.0f;  // keeps the compiler from deleting the loop
  float acc = 0.0f;
  for (std::size_t i = 0; i < 10'000; ++i) acc += fn(data.data(), data.data() + dim, dim);  // warm up
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < kCalls; ++i) {
    const std::size_t a = i % rows;
    const std::size_t b = (i * 7 + 3) % rows;
    acc += fn(data.data() + a * dim, data.data() + b * dim, dim);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  sink = acc;
  (void)sink;
  return std::chrono::duration<double, std::nano>(elapsed).count() / kCalls;
}

double ns_per_half(HalfDistanceFn fn, const std::vector<float>& q, const std::vector<std::uint16_t>& h,
                   std::size_t dim, std::size_t rows) {
  constexpr std::size_t kCalls = 2'000'000;
  volatile float sink = 0.0f;
  float acc = 0.0f;
  for (std::size_t i = 0; i < 10'000; ++i) acc += fn(q.data(), h.data() + dim, dim);
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < kCalls; ++i) {
    const std::size_t a = i % rows;
    const std::size_t b = (i * 7 + 3) % rows;
    acc += fn(q.data() + a * dim, h.data() + b * dim, dim);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  sink = acc;
  (void)sink;
  return std::chrono::duration<double, std::nano>(elapsed).count() / kCalls;
}

double ns_per_sq4(Sq8IntDotFn fn, const std::vector<std::int8_t>& w, const std::vector<std::uint8_t>& codes,
                  std::size_t dim, std::size_t stride, std::size_t rows) {
  constexpr std::size_t kCalls = 4'000'000;
  volatile std::int32_t sink = 0;
  std::int32_t acc = 0;
  for (std::size_t i = 0; i < 10'000; ++i) acc += fn(w.data(), codes.data(), dim);
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < kCalls; ++i) {
    const std::size_t b = (i * 7 + 3) % rows;
    acc += fn(w.data(), codes.data() + b * stride, dim);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  sink = acc;
  (void)sink;
  return std::chrono::duration<double, std::nano>(elapsed).count() / kCalls;
}

}  // namespace

int main() {
  constexpr std::size_t kRows = 16;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::printf("active SIMD level: %s\n\n", std::string(to_string(active_simd_level())).c_str());
  std::printf("%-10s %-12s %6s %12s %10s\n", "metric", "simd", "dim", "ns/call", "speedup");

  for (Metric metric : {Metric::L2, Metric::InnerProduct}) {
    for (std::size_t dim : {128, 384, 768, 960}) {
      std::vector<float> data(kRows * dim);
      for (float& x : data) x = uniform(rng);
      const double scalar = ns_per_call(get_distance_fn(metric, SimdLevel::Scalar), data, dim, kRows);
      for (SimdLevel level :
           {SimdLevel::Scalar, SimdLevel::AVX2, SimdLevel::AVX512, SimdLevel::NEON, SimdLevel::WasmSimd128}) {
        const DistanceFn fn = get_distance_fn(metric, level);
        if (fn == nullptr) continue;
        const double ns = level == SimdLevel::Scalar ? scalar : ns_per_call(fn, data, dim, kRows);
        std::printf("%-10s %-12s %6zu %12.2f %9.1fx\n", std::string(to_string(metric)).c_str(),
                    std::string(to_string(level)).c_str(), dim, ns, scalar / ns);
      }
    }
  }

  std::printf("\n");
  for (Metric metric : {Metric::L2, Metric::InnerProduct}) {
    for (std::size_t dim : {512, 768, 1024, 1536}) {
      std::vector<float> data(kRows * dim);
      for (float& x : data) x = uniform(rng);
      std::vector<std::uint16_t> half_data(kRows * dim);
      get_float_to_half_fn(active_simd_level())(data.data(), half_data.data(), data.size());
      const double scalar = ns_per_half(get_half_distance_fn(metric, SimdLevel::Scalar), data, half_data, dim, kRows);
      for (SimdLevel level : {SimdLevel::Scalar, SimdLevel::AVX2, SimdLevel::AVX512, SimdLevel::NEON}) {
        if (!simd_level_supported(level)) continue;
        const double ns = level == SimdLevel::Scalar
                              ? scalar
                              : ns_per_half(get_half_distance_fn(metric, level), data, half_data, dim, kRows);
        std::printf("%-10s %-12s %6zu %12.2f %9.1fx\n",
                    (std::string(to_string(metric)) + "-fp16").c_str(),
                    std::string(to_string(level)).c_str(), dim, ns, scalar / ns);
      }
    }
  }

  std::printf("\n");
  const auto sq4_variants = sq4_int_dot_variants();
  std::uniform_int_distribution<int> weight_dist(-kSq4IntWeightMax, kSq4IntWeightMax);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  for (std::size_t dim : {64, 128, 256, 512}) {
    const std::size_t stride = sq4::bytes(dim);
    std::vector<std::int8_t> w(dim);
    std::vector<std::uint8_t> codes(kRows * stride);
    for (auto& x : w) x = static_cast<std::int8_t>(weight_dist(rng));
    for (auto& c : codes) c = static_cast<std::uint8_t>(byte_dist(rng));
    const double scalar = ns_per_sq4(sq4_variants[0].second, w, codes, dim, stride, kRows);
    for (const auto& [name, fn] : sq4_variants) {
      const double ns = name == "scalar" ? scalar : ns_per_sq4(fn, w, codes, dim, stride, kRows);
      std::printf("%-10s %-12s %6zu %12.2f %9.1fx\n", "sq4-dot", std::string(name).c_str(), dim, ns, scalar / ns);
    }
  }
  return 0;
}
