#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <random>
#include <vector>

#include "epzero/auto.h"
#include "epzero/binary.h"
#include "epzero/gpu.h"
#include "epzero/hnsw.h"
#include "epzero/metadata.h"
#include "epzero/multivector.h"
#include "epzero/sparse.h"

namespace epzero {
namespace {

TEST(SparseIndex, BlockMaxWandMatchesBruteForceAndRoundTrips) {
  std::mt19937_64 rng(123);
  std::uniform_int_distribution<std::uint32_t> dim_dist(0, 199);
  std::uniform_real_distribution<float> val_dist(0.05f, 3.0f);

  SparseIndex idx;
  constexpr std::size_t kDocs = 600;
  std::vector<std::unordered_map<std::uint32_t, float>> docs(kDocs);
  for (std::size_t d = 0; d < kDocs; ++d) {
    std::vector<std::uint32_t> inds;
    std::vector<float> vals;
    for (int j = 0; j < 18; ++j) {
      const std::uint32_t dim = dim_dist(rng);
      const float v = val_dist(rng);
      inds.push_back(dim);
      vals.push_back(v);
      docs[d][dim] += v;
    }
    idx.add(1000 + d, inds.data(), vals.data(), inds.size());
  }
  EXPECT_EQ(idx.size(), kDocs);
  EXPECT_TRUE(idx.remove(1005));
  docs[5].clear();

  // Query against Block-Max WAND and verify exact match against brute-force dot products.
  std::vector<std::uint32_t> q_idx = {3, 17, 42, 88, 121, 177};
  std::vector<float> q_val = {1.2f, 0.8f, 2.5f, 0.4f, 1.7f, 0.9f};
  const auto got = idx.search(q_idx.data(), q_val.data(), q_idx.size(), 15);
  ASSERT_EQ(got.size(), 15u);

  std::vector<std::pair<float, std::uint64_t>> exact;
  for (std::size_t d = 0; d < kDocs; ++d) {
    if (d == 5) continue;
    float s = 0.0f;
    for (std::size_t j = 0; j < q_idx.size(); ++j) {
      if (const auto it = docs[d].find(q_idx[j]); it != docs[d].end()) s += q_val[j] * it->second;
    }
    if (s > 0.0f) exact.emplace_back(s, 1000 + d);
  }
  std::sort(exact.begin(), exact.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  for (std::size_t i = 0; i < 15; ++i) {
    EXPECT_EQ(got[i].label, exact[i].second);
    EXPECT_NEAR(-got[i].distance, exact[i].first, 1e-4f);
  }

  // Stress-test Block-Max WAND exactness across 20 varied random queries (different k and term counts).
  for (int trial = 0; trial < 20; ++trial) {
    std::vector<std::uint32_t> tq_idx;
    std::vector<float> tq_val;
    const int nterms = 3 + (trial % 8);
    for (int j = 0; j < nterms; ++j) {
      tq_idx.push_back(dim_dist(rng));
      tq_val.push_back(val_dist(rng));
    }
    const std::size_t tk = 5 + static_cast<std::size_t>(trial % 15);
    const auto tgot = idx.search(tq_idx.data(), tq_val.data(), tq_idx.size(), tk);
    std::unordered_map<std::uint32_t, float> qmap;
    for (std::size_t j = 0; j < tq_idx.size(); ++j) qmap[tq_idx[j]] += tq_val[j];
    std::vector<std::pair<float, std::uint64_t>> texact;
    for (std::size_t d = 0; d < kDocs; ++d) {
      if (d == 5) continue;
      float s = 0.0f;
      for (const auto& [dim, qw] : qmap) {
        if (const auto it = docs[d].find(dim); it != docs[d].end()) s += qw * it->second;
      }
      if (s > 0.0f) texact.emplace_back(s, 1000 + d);
    }
    std::sort(texact.begin(), texact.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const std::size_t exp_n = std::min(tk, texact.size());
    ASSERT_EQ(tgot.size(), exp_n);
    for (std::size_t i = 0; i < exp_n; ++i) {
      EXPECT_EQ(tgot[i].label, texact[i].second) << "trial=" << trial << " rank=" << i;
      EXPECT_NEAR(-tgot[i].distance, texact[i].first, 1e-4f) << "trial=" << trial << " rank=" << i;
    }
  }

  // Filtered search.
  std::vector<std::uint64_t> allowed = {1000, 1010, 1020, 1030, 1040};
  const auto filt = idx.search_filtered(q_idx.data(), q_val.data(), q_idx.size(), 3, allowed.data(), allowed.size());
  for (const auto& r : filt) {
    EXPECT_NE(std::find(allowed.begin(), allowed.end(), r.label), allowed.end());
  }

  // Compaction & save/load round-trip.
  const auto path = (std::filesystem::temp_directory_path() / "epzero_sparse_test.idx").string();
  idx.save(path);
  const SparseIndex loaded = SparseIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded.size(), kDocs - 1);
  const auto got2 = loaded.search(q_idx.data(), q_val.data(), q_idx.size(), 15);
  ASSERT_EQ(got2.size(), got.size());
  for (std::size_t i = 0; i < got.size(); ++i) EXPECT_EQ(got2[i].label, got[i].label);
}

TEST(MultiVectorIndex, ColBertMaxSimFp32AndSq8AndSaveLoad) {
  std::mt19937_64 rng(77);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t dim = 32;

  MultiVectorIndex fp32({.dim = dim, .metric = Metric::Cosine, .quantize_sq8 = false});
  MultiVectorIndex sq8({.dim = dim, .metric = Metric::Cosine, .quantize_sq8 = true});

  for (std::uint64_t doc = 0; doc < 40; ++doc) {
    const std::size_t nt = 6 + (doc % 5);
    std::vector<float> toks(nt * dim);
    for (float& x : toks) x = normal(rng);
    // Make doc 7 strongly aligned with basis vector 0 on token 0 and basis vector 1 on token 1.
    if (doc == 7) {
      std::fill(toks.begin(), toks.begin() + dim, 0.0f);
      toks[0] = 10.0f;
      std::fill(toks.begin() + dim, toks.begin() + 2 * dim, 0.0f);
      toks[dim + 1] = 10.0f;
    }
    fp32.add(doc, toks.data(), nt);
    sq8.add(doc, toks.data(), nt);
  }
  EXPECT_EQ(fp32.size(), 40u);
  EXPECT_EQ(sq8.size(), 40u);

  std::vector<float> q(2 * dim, 0.0f);
  q[0] = 1.0f;
  q[dim + 1] = 1.0f;

  const auto r_fp32 = fp32.search(q.data(), 2, 5);
  const auto r_sq8 = sq8.search(q.data(), 2, 5);
  ASSERT_FALSE(r_fp32.empty());
  ASSERT_FALSE(r_sq8.empty());
  EXPECT_EQ(r_fp32[0].label, 7u);
  EXPECT_EQ(r_sq8[0].label, 7u);
  EXPECT_NEAR(-r_fp32[0].distance, 2.0f, 1e-4f);
  EXPECT_NEAR(-r_sq8[0].distance, 2.0f, 0.05f);

  // Filtered rerank + save/load.
  std::vector<std::uint64_t> cands = {1, 7, 12, 20};
  const auto reranked = sq8.search_filtered(q.data(), 2, 2, cands.data(), cands.size());
  ASSERT_EQ(reranked.size(), 2u);
  EXPECT_EQ(reranked[0].label, 7u);

  const auto path = (std::filesystem::temp_directory_path() / "epzero_mv_test.idx").string();
  sq8.save(path);
  const MultiVectorIndex loaded = MultiVectorIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded.size(), 40u);
  EXPECT_EQ(loaded.search(q.data(), 2, 1)[0].label, 7u);
}

TEST(BinaryIndex, HammingHnswAndSaveLoad) {
  std::mt19937_64 rng(99);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t bits = 256;

  BinaryIndex idx({.dim_bits = bits, .M = 16, .ef_construction = 96, .seed = 42});
  std::vector<float> target(bits);
  for (std::uint64_t i = 0; i < 400; ++i) {
    std::vector<float> v(bits);
    for (float& x : v) x = normal(rng);
    if (i == 123) target = v;
    idx.add_float(i, v.data(), bits);
  }
  const auto hits = idx.search_float(target.data(), bits, 5, 64);
  ASSERT_EQ(hits.size(), 5u);
  EXPECT_EQ(hits[0].label, 123u);
  EXPECT_EQ(hits[0].distance, 0.0f);

  const auto path = (std::filesystem::temp_directory_path() / "epzero_bin_test.idx").string();
  idx.save(path);
  const BinaryIndex loaded = BinaryIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded.size(), 400u);
  const auto hits2 = loaded.search_float(target.data(), bits, 1, 64);
  EXPECT_EQ(hits2[0].label, 123u);
  EXPECT_EQ(hits2[0].distance, 0.0f);
}

TEST(MetadataIndexV2, ArraysGeoRadiusAndTrigrams) {
  MetadataIndex meta;
  meta.enable_trigram_index("title");
  EXPECT_TRUE(meta.has_trigram_index("title"));

  meta.set(1, {{"tags", std::vector<std::string>{"ai", "cpp", "gpu"}},
               {"scores", std::vector<std::int64_t>{10, 20, 30}},
               {"loc", GeoPoint{33.7756, -84.3963}},  // Atlanta (GT)
               {"title", std::string("Fast Vector Search Engine")}});
  meta.set(2, {{"tags", std::vector<std::string>{"ai", "python"}},
               {"scores", std::vector<std::int64_t>{5, 15}},
               {"loc", GeoPoint{33.7490, -84.3880}},  // Downtown Atlanta (~3km)
               {"title", std::string("Python Bindings for Vectors")}});
  meta.set(3, {{"tags", std::vector<std::string>{"rust", "db"}},
               {"loc", GeoPoint{37.7749, -122.4194}},  // San Francisco
               {"title", std::string("Distributed Storage System")}});

  // $contains_all
  MetaCondition all_c;
  all_c.field = "tags";
  all_c.contains_all = {std::string("ai"), std::string("gpu")};
  EXPECT_EQ(meta.select({all_c}), (std::vector<std::uint64_t>{1}));

  // $contains_any
  MetaCondition any_c;
  any_c.field = "tags";
  any_c.contains_any = {std::string("python"), std::string("rust")};
  EXPECT_EQ(meta.select({any_c}), (std::vector<std::uint64_t>{2, 3}));

  // $geo_radius (10 km around Georgia Tech)
  MetaCondition geo_c;
  geo_c.field = "loc";
  geo_c.geo_center = GeoPoint{33.7756, -84.3963};
  geo_c.geo_radius_m = 10'000.0;
  EXPECT_EQ(meta.select({geo_c}), (std::vector<std::uint64_t>{1, 2}));

  // Trigram-accelerated $contains (case-insensitive)
  MetaCondition tg_c;
  tg_c.field = "title";
  tg_c.contains = "vector";
  tg_c.case_insensitive = true;
  EXPECT_EQ(meta.select({tg_c}), (std::vector<std::uint64_t>{1, 2}));

  // Save/load v2 round-trip.
  const auto path = (std::filesystem::temp_directory_path() / "epzero_meta_v2.idx").string();
  meta.save(path);
  const MetadataIndex loaded = MetadataIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_TRUE(loaded.has_trigram_index("title"));
  EXPECT_EQ(loaded.select({all_c}), (std::vector<std::uint64_t>{1}));
  EXPECT_EQ(loaded.select({geo_c}), (std::vector<std::uint64_t>{1, 2}));
  EXPECT_EQ(loaded.select({tg_c}), (std::vector<std::uint64_t>{1, 2}));
}

TEST(HnswModalities, ExtendedRabitq4BitCompressedOnlyAndPayloadLinksAndInt8) {
  std::mt19937_64 rng(55);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t n = 1000;
  constexpr std::size_t dim = 128;

  std::vector<float> base(n * dim);
  for (float& x : base) x = normal(rng);

  // 4-bit Extended RaBitQ with keep_vectors = false (zero-rerank ~7.5x RAM compression).
  HnswParams p{.dim = dim,
               .metric = Metric::L2,
               .max_elements = n,
               .M = 16,
               .ef_construction = 100,
               .quantization = Quantization::RaBitQ,
               .keep_vectors = false,
               .code_bits = 4};
  HnswIndex rbq4(p);
  rbq4.train(base.data(), n);
  for (std::size_t i = 0; i < n; ++i) rbq4.add(i, base.data() + i * dim);

  std::size_t hits = 0;
  for (std::size_t q = 0; q < 50; ++q) {
    const auto res = rbq4.search(base.data() + q * dim, 1, {.ef = 64});
    if (!res.empty() && res[0].label == q) ++hits;
  }
  EXPECT_GE(hits, 45u);

  const auto path = (std::filesystem::temp_directory_path() / "epzero_rbq4.idx").string();
  rbq4.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded->params().code_bits, 4u);
  EXPECT_FALSE(loaded->params().keep_vectors);
  EXPECT_EQ(loaded->search(base.data(), 1, {.ef = 64})[0].label, 0u);

  // Payload-aware shortcut links + add_int8.
  HnswParams fp{.dim = 32, .metric = Metric::Cosine, .max_elements = 400, .M = 8, .ef_construction = 64};
  HnswIndex idx(fp);
  std::vector<std::uint64_t> tenant_a, tenant_b;
  std::uniform_int_distribution<int> i8d(-127, 127);
  for (std::uint64_t i = 0; i < 400; ++i) {
    std::vector<std::int8_t> v(32);
    for (auto& c : v) c = static_cast<std::int8_t>(i8d(rng));
    v[0] = 100;
    idx.add_int8(i, v.data());
    if (i < 20) tenant_a.push_back(i);
    else tenant_b.push_back(i);
  }
  const std::size_t edges = idx.build_payload_links({tenant_a, tenant_b}, 6);
  EXPECT_GT(edges, 0u);
  EXPECT_EQ(idx.payload_link_count(), edges);

  const auto flt = idx.make_filter(tenant_a.data(), tenant_a.size());
  std::vector<float> qvec(32, 0.0f);
  qvec[0] = 1.0f;
  const auto fres = idx.search(qvec.data(), 5, {.ef = 32, .filter = &flt, .strategy = FilterStrategy::Inline});
  ASSERT_EQ(fres.size(), 5u);
  for (const auto& r : fres) EXPECT_LT(r.label, 20u);
}

TEST(AutoSpeedup, FlatHighDimPicksFourBitAtModerateRecall) {
  std::mt19937_64 rng(2026);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t n = 2000;
  constexpr std::size_t dim = 384;
  std::vector<float> flat(n * dim);
  for (float& x : flat) x = normal(rng);

  const AutoPlan p95 = plan_auto(flat.data(), n, dim, AutoOptions{.recall = 0.95f});
  EXPECT_EQ(p95.params.nav_dim, 0u);
  EXPECT_EQ(p95.code_bits, 4u);

  const AutoPlan p99 = plan_auto(flat.data(), n, dim, AutoOptions{.recall = 0.99f});
  EXPECT_EQ(p99.code_bits, 8u);
}

TEST(GpuBackend, AvailableOrCleanStub) {
  if (!gpu_available()) {
    EXPECT_EQ(gpu_device_count(), 0);
    EXPECT_THROW(GpuIndex(16, Metric::L2), std::runtime_error);
    return;
  }
  const auto info = gpu_device_info(0);
  EXPECT_FALSE(info.name.empty());
  EXPECT_GT(info.total_vram_bytes, 0u);

  std::mt19937_64 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t n = 512, qn = 16, dim = 64, k = 5;
  std::vector<float> base(n * dim), queries(qn * dim);
  for (float& x : base) x = normal(rng);
  for (float& x : queries) x = normal(rng);

  // GpuIndex FP32 exact parity vs CPU HnswIndex::exact_search.
  GpuIndex gpu(dim, Metric::L2, /*use_fp16=*/false);
  gpu.add_batch(nullptr, base.data(), n);
  std::vector<std::uint64_t> glbl(qn * k);
  std::vector<float> gdist(qn * k);
  gpu.search_batch(queries.data(), qn, k, glbl.data(), gdist.data());

  HnswIndex cpu({.dim = dim, .metric = Metric::L2, .max_elements = n, .M = 16, .ef_construction = 100});
  for (std::size_t i = 0; i < n; ++i) cpu.add(i, base.data() + i * dim);
  for (std::size_t q = 0; q < qn; ++q) {
    const auto exact = cpu.exact_search(queries.data() + q * dim, k);
    EXPECT_EQ(glbl[q * k], exact[0].label);
    EXPECT_NEAR(gdist[q * k], exact[0].distance, 1e-3f);
  }

  // GpuHnswIndex CAGRA-style warp-cooperative traversal.
  auto ghnsw = GpuHnswIndex::from_index(cpu, /*use_fp16=*/true);
  std::vector<std::uint64_t> hlbl(qn * k);
  std::vector<float> hdist(qn * k);
  ghnsw->search_batch(queries.data(), qn, k, 64, hlbl.data(), hdist.data());
  std::size_t top1_hits = 0;
  for (std::size_t q = 0; q < qn; ++q) {
    if (hlbl[q * k] == glbl[q * k]) ++top1_hits;
  }
  EXPECT_GE(top1_hits, qn - 2);
}

}  // namespace
}  // namespace epzero
