#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "../src/sq4.h"
#include "epzero/distance.h"

namespace epzero {
namespace {

constexpr SimdLevel kAllLevels[] = {SimdLevel::Scalar, SimdLevel::AVX2, SimdLevel::AVX512, SimdLevel::NEON,
                                    SimdLevel::WasmSimd128};

std::vector<float> random_vector(std::size_t dim, std::mt19937& rng) {
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> v(dim);
  for (float& x : v) x = uniform(rng);
  return v;
}

// Every compiled-in kernel must match the scalar reference, including the tail handling for
// dimensions that are not a multiple of the vector width.
TEST(Distance, SimdKernelsMatchScalarForAllDimensions) {
  std::mt19937 rng(7);
  for (Metric metric : {Metric::L2, Metric::InnerProduct}) {
    const DistanceFn reference = get_distance_fn(metric, SimdLevel::Scalar);
    for (SimdLevel level : kAllLevels) {
      const DistanceFn fn = get_distance_fn(metric, level);
      if (fn == nullptr) continue;
      for (std::size_t dim = 1; dim <= 300; ++dim) {
        const auto a = random_vector(dim, rng);
        const auto b = random_vector(dim, rng);
        const float expected = reference(a.data(), b.data(), dim);
        EXPECT_NEAR(fn(a.data(), b.data(), dim), expected, 1e-4f * std::max(1.0f, std::abs(expected)))
            << to_string(level) << " " << to_string(metric) << " dim=" << dim;
      }
    }
  }
}

TEST(Distance, Sq8KernelsMatchScalarForAllDimensions) {
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> byte(0, 255);
  const Sq8DotFn reference = get_sq8_dot_fn(SimdLevel::Scalar);
  for (SimdLevel level : kAllLevels) {
    const Sq8DotFn fn = get_sq8_dot_fn(level);
    EXPECT_EQ(fn != nullptr, simd_level_supported(level)) << to_string(level);
    if (fn == nullptr) continue;
    for (std::size_t dim = 1; dim <= 300; ++dim) {
      const auto w = random_vector(dim, rng);
      std::vector<std::uint8_t> codes(dim);
      for (auto& c : codes) c = static_cast<std::uint8_t>(byte(rng));
      const float expected = reference(w.data(), codes.data(), dim);
      EXPECT_NEAR(fn(w.data(), codes.data(), dim), expected, 1e-3f * std::max(1.0f, std::abs(expected)))
          << to_string(level) << " dim=" << dim;
    }
  }
}

// Integer kernels are exact: every variant this CPU runs must equal the scalar sum, at the weight
// bound and for dimensions that leave every kind of tail.
TEST(Distance, Sq8IntKernelsMatchScalarExactly) {
  std::mt19937 rng(13);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> weight(-kSq8IntWeightMax, kSq8IntWeightMax);
  const auto variants = sq8_int_dot_variants();
  for (std::size_t dim = 1; dim <= 400; ++dim) {
    std::vector<std::int8_t> w(dim);
    std::vector<std::uint8_t> codes(dim);
    for (auto& x : w) x = static_cast<std::int8_t>(weight(rng));
    for (auto& c : codes) c = static_cast<std::uint8_t>(byte(rng));
    if (dim % 7 == 0) {  // the extremes, where the AVX2 pair sums are largest
      for (std::size_t i = 0; i < dim; ++i) {
        w[i] = static_cast<std::int8_t>(i % 2 ? kSq8IntWeightMax : -kSq8IntWeightMax);
        codes[i] = 255;
      }
    }
    const std::int32_t expected = variants[0].second(w.data(), codes.data(), dim);
    for (const auto& [name, fn] : variants) EXPECT_EQ(fn(w.data(), codes.data(), dim), expected) << name << " dim=" << dim;
  }
  for (SimdLevel level : kAllLevels) {
    if (!simd_level_supported(level)) EXPECT_EQ(get_sq8_int_dot_fn(level), nullptr) << to_string(level);
  }
}

// 4-bit codes: the scalar kernel against a plain sum over the unpacked codes (which checks the packed
// layout), and every compiled-in kernel against the scalar one, at every padded length from 32 to 1,056
// (whole 128-, 64- and 32-code blocks in every combination) and at the extremes of codes and weights.
TEST(Distance, Sq4IntKernelsMatchScalarExactly) {
  std::mt19937 rng(17);
  std::uniform_int_distribution<int> nibble(0, 15);
  std::uniform_int_distribution<int> weight(-kSq4IntWeightMax, kSq4IntWeightMax);
  const auto variants = sq4_int_dot_variants();
  for (std::size_t dim = 1; dim <= 1056; dim += dim < 200 ? 1 : 31) {
    const std::size_t padded = sq4::padded(dim);
    std::vector<std::int8_t> w(padded, 0);  // padding weights are 0, as the scorer makes them
    std::vector<std::uint8_t> values(dim), packed(sq4::bytes(dim));
    for (std::size_t i = 0; i < dim; ++i) w[i] = static_cast<std::int8_t>(weight(rng));
    for (auto& c : values) c = static_cast<std::uint8_t>(nibble(rng));
    if (dim % 5 == 0) {
      for (std::size_t i = 0; i < dim; ++i) {
        w[i] = static_cast<std::int8_t>(i % 2 ? kSq4IntWeightMax : -kSq4IntWeightMax);
        values[i] = 15;
      }
    }
    sq4::pack(values.data(), dim, packed.data());
    std::int32_t plain = 0;
    for (std::size_t i = 0; i < dim; ++i) {
      ASSERT_EQ(sq4::get(packed.data(), i, dim), values[i]) << "dim=" << dim << " i=" << i;
      plain += static_cast<std::int32_t>(w[i]) * values[i];
    }
    for (const auto& [name, fn] : variants) EXPECT_EQ(fn(w.data(), packed.data(), padded), plain) << name << " dim=" << dim;
    std::vector<float> mins(dim), scales(dim), decoded(dim);
    for (std::size_t i = 0; i < dim; ++i) {
      mins[i] = -0.5f + 0.01f * static_cast<float>(i % 17);
      scales[i] = 0.05f + 0.002f * static_cast<float>(i % 13);
    }
    sq4::decode_affine(packed.data(), dim, mins.data(), scales.data(), decoded.data());
    for (std::size_t i = 0; i < dim; ++i) {
      EXPECT_FLOAT_EQ(decoded[i], mins[i] + static_cast<float>(values[i]) * scales[i]) << "dim=" << dim << " i=" << i;
    }
  }
  for (SimdLevel level : kAllLevels) EXPECT_NE(get_sq4_int_dot_fn(level, 256), nullptr) << to_string(level);
}

TEST(Distance, BatchedSq8AndSq4KernelsMatchScalarExactly) {
  std::mt19937 rng(23);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> nibble(0, 15);
  std::uniform_int_distribution<int> w8(-kSq8IntWeightMax, kSq8IntWeightMax);
  std::uniform_int_distribution<int> w4(-kSq4IntWeightMax, kSq4IntWeightMax);

  const auto sq8_x4 = sq8_int_dot_x4_variants();
  const auto mv4 = sq8_int_matvec4_variants();
  for (std::size_t dim = 1; dim <= 300; ++dim) {
    std::vector<std::int8_t> w(dim), r0(dim), r1(dim), r2(dim), r3(dim);
    std::vector<std::uint8_t> c0(dim), c1(dim), c2(dim), c3(dim);
    for (std::size_t i = 0; i < dim; ++i) {
      w[i] = static_cast<std::int8_t>(w8(rng));
      r0[i] = static_cast<std::int8_t>(w8(rng));
      r1[i] = static_cast<std::int8_t>(w8(rng));
      r2[i] = static_cast<std::int8_t>(w8(rng));
      r3[i] = static_cast<std::int8_t>(w8(rng));
      c0[i] = static_cast<std::uint8_t>(byte(rng));
      c1[i] = static_cast<std::uint8_t>(byte(rng));
      c2[i] = static_cast<std::uint8_t>(byte(rng));
      c3[i] = static_cast<std::uint8_t>(byte(rng));
    }
    std::int32_t expected_x4[4], expected_mv[4];
    sq8_x4[0].second(w.data(), c0.data(), c1.data(), c2.data(), c3.data(), dim, expected_x4);
    mv4[0].second(r0.data(), r1.data(), r2.data(), r3.data(), c0.data(), dim, expected_mv);
    for (const auto& [name, fn] : sq8_x4) {
      std::int32_t got[4] = {};
      fn(w.data(), c0.data(), c1.data(), c2.data(), c3.data(), dim, got);
      for (int k = 0; k < 4; ++k) EXPECT_EQ(got[k], expected_x4[k]) << name << " dim=" << dim << " k=" << k;
    }
    for (const auto& [name, fn] : mv4) {
      std::int32_t got[4] = {};
      fn(r0.data(), r1.data(), r2.data(), r3.data(), c0.data(), dim, got);
      for (int k = 0; k < 4; ++k) EXPECT_EQ(got[k], expected_mv[k]) << name << " dim=" << dim << " k=" << k;
    }
  }

  const auto sq4_x4 = sq4_int_dot_x4_variants();
  for (std::size_t dim = 32; dim <= 1056; dim += dim < 256 ? 32 : 96) {
    const std::size_t padded = sq4::padded(dim);
    std::vector<std::int8_t> w(padded, 0);
    for (std::size_t i = 0; i < dim; ++i) w[i] = static_cast<std::int8_t>(w4(rng));
    std::vector<std::uint8_t> p[4];
    for (int k = 0; k < 4; ++k) {
      std::vector<std::uint8_t> vals(dim);
      for (auto& v : vals) v = static_cast<std::uint8_t>(nibble(rng));
      p[k].resize(sq4::bytes(dim));
      sq4::pack(vals.data(), dim, p[k].data());
    }
    std::int32_t expected[4];
    sq4_x4[0].second(w.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), padded, expected);
    for (const auto& [name, fn] : sq4_x4) {
      std::int32_t got[4] = {};
      fn(w.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), padded, got);
      for (int k = 0; k < 4; ++k) EXPECT_EQ(got[k], expected[k]) << name << " dim=" << dim << " k=" << k;
    }
    // Also verify the active Sq4Kernels bundle (including pre-permuted AVX-512 VNNI when supported).
    const Sq4Kernels active = get_sq4_kernels(active_simd_level(), padded);
    std::vector<std::int8_t> wp = w;
    if (active.prepack_avx512) sq4_prepack_weights_avx512(wp.data(), padded);
    for (int k = 0; k < 4; ++k) {
      EXPECT_EQ(active.dot1(wp.data(), p[k].data(), padded), expected[k]) << "active.dot1 dim=" << dim << " k=" << k;
    }
    std::int32_t got4[4] = {};
    active.dot4(wp.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), padded, got4);
    for (int k = 0; k < 4; ++k) EXPECT_EQ(got4[k], expected[k]) << "active.dot4 dim=" << dim << " k=" << k;
  }
}

TEST(Distance, BatchedFloatAndHalfKernelsMatchScalar) {
  std::mt19937 rng(29);
  const auto to_half = get_float_to_half_fn(active_simd_level());
  for (Metric metric : {Metric::L2, Metric::InnerProduct}) {
    const DistanceFn ref_f = get_distance_fn(metric, SimdLevel::Scalar);
    const HalfDistanceFn ref_h = get_half_distance_fn(metric, SimdLevel::Scalar);
    for (SimdLevel level : kAllLevels) {
      const DistanceX4Fn fn_f = get_distance_x4_fn(metric, level);
      if (fn_f == nullptr) continue;
      const HalfDistanceX4Fn fn_h = get_half_distance_x4_fn(metric, level);
      for (std::size_t dim : {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 257}) {
        const auto q = random_vector(dim, rng);
        const auto b0 = random_vector(dim, rng);
        const auto b1 = random_vector(dim, rng);
        const auto b2 = random_vector(dim, rng);
        const auto b3 = random_vector(dim, rng);
        float got_f[4] = {};
        fn_f(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), dim, got_f);
        const float* bs[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
        for (int k = 0; k < 4; ++k) {
          const float exp = ref_f(q.data(), bs[k], dim);
          EXPECT_NEAR(got_f[k], exp, 1e-4f * std::max(1.0f, std::abs(exp)))
              << to_string(level) << " float dim=" << dim << " k=" << k;
        }
        std::vector<std::uint16_t> h0(dim), h1(dim), h2(dim), h3(dim);
        to_half(b0.data(), h0.data(), dim);
        to_half(b1.data(), h1.data(), dim);
        to_half(b2.data(), h2.data(), dim);
        to_half(b3.data(), h3.data(), dim);
        float got_h[4] = {};
        fn_h(q.data(), h0.data(), h1.data(), h2.data(), h3.data(), dim, got_h);
        const std::uint16_t* hs[4] = {h0.data(), h1.data(), h2.data(), h3.data()};
        for (int k = 0; k < 4; ++k) {
          const float exp = ref_h(q.data(), hs[k], dim);
          EXPECT_NEAR(got_h[k], exp, 1e-4f * std::max(1.0f, std::abs(exp)))
              << to_string(level) << " half dim=" << dim << " k=" << k;
        }
      }
    }
  }
}

TEST(Distance, KnownValues) {
  const float a[] = {1, 2, 3};
  const float b[] = {4, 6, 3};
  EXPECT_FLOAT_EQ(get_distance_fn(Metric::L2)(a, b, 3), 25.0f);          // 9 + 16 + 0
  EXPECT_FLOAT_EQ(get_distance_fn(Metric::InnerProduct)(a, b, 3), -24.0f);  // 1 - (4 + 12 + 9)
}

TEST(Distance, UnsupportedLevelReturnsNull) {
  for (SimdLevel level : kAllLevels) {
    EXPECT_EQ(get_distance_fn(Metric::L2, level) != nullptr, simd_level_supported(level)) << to_string(level);
  }
  EXPECT_TRUE(simd_level_supported(active_simd_level()));
}

TEST(Distance, NormalizeProducesUnitVectorAndIgnoresZero) {
  float v[] = {3, 4};
  normalize(v, 2);
  EXPECT_FLOAT_EQ(v[0], 0.6f);
  EXPECT_FLOAT_EQ(v[1], 0.8f);
  float zero[] = {0, 0};
  normalize(zero, 2);
  EXPECT_EQ(zero[0], 0.0f);
}

}  // namespace
}  // namespace epzero
