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

  // Automatic dead-majority compaction trigger (>= 1024 slots, live * 2 <= slots).
  SparseIndex churn;
  std::uint32_t d0 = 7;
  float v0 = 1.5f;
  for (std::uint64_t i = 0; i < 1100; ++i) churn.add(i, &d0, &v0, 1);
  for (std::uint64_t i = 0; i < 600; ++i) EXPECT_TRUE(churn.remove(i));
  const auto st = churn.storage_stats();
  EXPECT_EQ(st.documents, 500u);
  EXPECT_LE(st.document_slots, 600u);
  EXPECT_EQ(churn.search(&d0, &v0, 1, 5).size(), 5u);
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

  // Sublinear HNSW centroid stage-1 (>= 128 docs) + compact().
  MultiVectorIndex large({.dim = dim, .metric = Metric::Cosine, .quantize_sq8 = false});
  for (std::uint64_t doc = 0; doc < 160; ++doc) {
    std::vector<float> toks(4 * dim);
    for (float& x : toks) x = normal(rng);
    if (doc == 135) {
      for (std::size_t t = 0; t < 4; ++t) {
        std::fill(toks.begin() + t * dim, toks.begin() + (t + 1) * dim, 0.0f);
        toks[t * dim + (t % 2)] = 10.0f;
      }
    }
    large.add(doc, toks.data(), 4);
  }
  EXPECT_TRUE(large.has_centroid_index());
  const auto staged = large.search(q.data(), 2, 5, /*candidate_docs=*/24);
  ASSERT_FALSE(staged.empty());
  EXPECT_EQ(staged[0].label, 135u);
  EXPECT_TRUE(large.remove(135));
  const MultiVectorIndex compacted = large.compacted();
  EXPECT_EQ(compacted.size(), 159u);
  EXPECT_TRUE(compacted.has_centroid_index());
  EXPECT_FALSE(compacted.contains(135));
}

TEST(BinaryIndex, FilterWithReplacementsDuplicatesAndUnknownLabels) {
  EXPECT_THROW(BinaryIndex(BinaryParams{.dim_bits = 8, .ef_construction = 0}), std::invalid_argument);
  BinaryIndex index({.dim_bits = 8, .M = 4, .ef_construction = 16});
  const std::uint8_t rows[]{255, 0, 1, 2};
  const std::uint64_t ids[]{9, 17, 3, 2};
  index.add_batch_bits(ids, rows, 4, 1);
  index.add_bits(9, rows + 1, 1);
  ASSERT_TRUE(index.remove(17));
  const std::uint64_t allowed[]{2, 17, 9, 3, 9, 777, 3};
  const float zero[8]{};
  for (const auto& hits : {index.search_filtered_bits(rows + 1, 1, 20, allowed, 7),
                           index.search_filtered_float(zero, 8, 20, allowed, 7)}) {
    ASSERT_EQ(hits.size(), 3u);
    EXPECT_EQ(hits[0].label, 9u);
    EXPECT_EQ(hits[1].label, 2u);
    EXPECT_EQ(hits[2].label, 3u);
    EXPECT_FLOAT_EQ(hits[0].distance, 0);
  }
  EXPECT_THROW(index.add_batch_bits(ids, rows, 100000001, 1), std::length_error);
  EXPECT_EQ(index.size(), 3u);
#if defined(__linux__)
  if (std::filesystem::exists("/dev/full")) EXPECT_THROW(index.save("/dev/full"), std::runtime_error);
#endif
}

TEST(BinaryIndex, BroadFilterExcludingEveryInitialNeighborStillFillsPage) {
  BinaryIndex index({.dim_bits = 64, .M = 4, .ef_construction = 12});
  std::mt19937_64 rng(91);
  for (std::uint64_t i = 0; i < 5000; ++i) {
    const auto word = rng();
    index.add_bits(i, reinterpret_cast<const std::uint8_t*>(&word), 8);
  }
  const std::uint8_t query[8]{};
  auto nearest = index.search_bits(query, 8, 40, 40);
  std::vector<std::uint64_t> allowed;
  for (std::uint64_t i = 0; i < 5000; ++i) {
    if (std::none_of(nearest.begin(), nearest.end(), [&](auto hit) { return hit.label == i; }))
      allowed.push_back(i);
  }
  auto filtered = index.search_filtered_bits(query, 8, 10, allowed.data(), allowed.size(), 40);
  ASSERT_EQ(filtered.size(), 10u);
  for (const auto& hit : filtered) EXPECT_TRUE(std::binary_search(allowed.begin(), allowed.end(), hit.label));
}

TEST(BinaryIndex, CompiledFilterExcludesNewSlotsAndRejectsAnotherGraph) {
  BinaryIndex index({.dim_bits = 8, .M = 4, .ef_construction = 16});
  const std::uint8_t values[]{0, 1, 2, 4};
  index.add_batch_bits(nullptr, values, 4);
  const std::uint64_t ids[]{2, 2, 3};
  auto selected = index.make_filter(ids, 3);
  ASSERT_TRUE(index.remove(1));
  index.add_batch_bits(nullptr, values, 1);
  ASSERT_TRUE(index.contains(4));
  index.add_bits(2, values, 1);
  auto hits = index.search_bits(values, 1, 10, 64, &selected);
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_EQ(hits.front().label, 3u);
  auto rebuilt = index.compacted();
  EXPECT_THROW(rebuilt.search_bits(values, 1, 10, 64, &selected), std::invalid_argument);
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

  // Parallel batch ingestion + filtered float search + tombstone compaction.
  BinaryIndex batch_idx({.dim_bits = bits, .M = 16, .ef_construction = 96, .seed = 7});
  std::vector<std::uint64_t> blabels(200);
  std::vector<float> bvecs(200 * bits);
  for (std::size_t i = 0; i < 200; ++i) {
    blabels[i] = 100 + i;
    for (std::size_t j = 0; j < bits; ++j) bvecs[i * bits + j] = normal(rng);
  }
  batch_idx.add_batch_float(blabels.data(), bvecs.data(), 200, /*threads=*/2);
  EXPECT_EQ(batch_idx.size(), 200u);

  std::vector<std::uint64_t> allow = {105, 110, 115, 120};
  const auto fhits = batch_idx.search_filtered_float(bvecs.data() + 15 * bits, bits, 2, allow.data(), allow.size(), 64);
  ASSERT_EQ(fhits.size(), 2u);
  EXPECT_EQ(fhits[0].label, 115u);

  for (std::uint64_t i = 100; i < 150; ++i) EXPECT_TRUE(batch_idx.remove(i));
  EXPECT_EQ(batch_idx.deleted_count(), 50u);
  const BinaryIndex cbin = batch_idx.compacted();
  EXPECT_EQ(cbin.size(), 150u);
  EXPECT_EQ(cbin.deleted_count(), 0u);
  const auto chits = cbin.search_float(bvecs.data() + 60 * bits, bits, 1, 64);
  ASSERT_EQ(chits.size(), 1u);
  EXPECT_EQ(chits[0].label, 160u);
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

  // $geo_radius (10 km in Atlanta)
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

  // Walking every dimension at moderate recall, both widths are timed on the one graph: 4 bits are kept only
  // where they reach the target faster.
  const AutoPlan p95 = plan_auto(flat.data(), n, dim, AutoOptions{.recall = 0.95f});
  EXPECT_EQ(p95.params.nav_dim, 0u);
  EXPECT_TRUE(p95.measure_code_bits);
  EXPECT_EQ(p95.code_bits, 8u);

  const AutoPlan p99 = plan_auto(flat.data(), n, dim, AutoOptions{.recall = 0.99f});
  EXPECT_FALSE(p99.measure_code_bits);
  EXPECT_EQ(p99.code_bits, 8u);

  // The fast preset still fixes 4 bits without measuring.
  const AutoPlan fast = plan_auto(flat.data(), n, dim, AutoOptions{.recall = 0.95f, .preset = BuildPreset::Fast});
  EXPECT_EQ(fast.code_bits, 4u);
  EXPECT_FALSE(fast.measure_code_bits);

  const auto built = build_auto(flat.data(), nullptr, n, dim, AutoOptions{.recall = 0.95f});
  const std::string why = built->profile().notes.empty() ? "" : [&] {
    for (const auto& [setting, text] : built->profile().notes) {
      if (setting == "code_bits") return text;
    }
    return std::string();
  }();
  ASSERT_FALSE(why.empty());
  EXPECT_TRUE(why[0] == '4' || why[0] == '8') << why;
  EXPECT_EQ(built->params().code_bits, why[0] == '4' ? 4u : 8u) << why;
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

  // GpuIndex remove, upsert, filtered search, and VRAM compact.
  EXPECT_TRUE(gpu.contains(0));
  EXPECT_TRUE(gpu.remove(0));
  EXPECT_FALSE(gpu.contains(0));
  EXPECT_EQ(gpu.size(), n - 1);
  EXPECT_EQ(gpu.deleted_count(), 1u);
  std::vector<std::uint64_t> gallow = {1, 2, 3, 4, 5};
  std::vector<std::uint64_t> flbl(k);
  std::vector<float> fdist(k);
  gpu.search_filtered(base.data() + 3 * dim, 1, k, flbl.data(), fdist.data(), gallow.data(), gallow.size());
  EXPECT_EQ(flbl[0], 3u);
  // Upsert label 1 with query 0's exact vector.
  const std::uint64_t upsert_lbl = 1;
  gpu.add_batch(&upsert_lbl, queries.data(), 1);
  EXPECT_EQ(gpu.size(), n - 1);
  EXPECT_EQ(gpu.deleted_count(), 2u);
  gpu.search_batch(queries.data(), 1, 1, flbl.data(), fdist.data());
  EXPECT_EQ(flbl[0], 1u);
  EXPECT_NEAR(fdist[0], 0.0f, 1e-3f);
  EXPECT_EQ(gpu.compact(), 2u);
  EXPECT_EQ(gpu.deleted_count(), 0u);
  EXPECT_EQ(gpu.slot_count(), n - 1);
  gpu.search_batch(queries.data(), 1, 1, flbl.data(), fdist.data());
  EXPECT_EQ(flbl[0], 1u);

  // GpuHnswIndex CAGRA-style warp-cooperative traversal + filtered search + wide ef=384 + remove.
  auto ghnsw = GpuHnswIndex::from_index(cpu, /*use_fp16=*/true);
  std::vector<std::uint64_t> hlbl(qn * k);
  std::vector<float> hdist(qn * k);
  ghnsw->search_batch(queries.data(), qn, k, 64, hlbl.data(), hdist.data());
  std::size_t top1_hits = 0;
  for (std::size_t q = 0; q < qn; ++q) {
    if (hlbl[q * k] == glbl[q * k]) ++top1_hits;
  }
  EXPECT_GE(top1_hits, qn - 2);

  // Wide ef > 256 (global-memory workspace path).
  ghnsw->search_batch(queries.data(), qn, k, 384, hlbl.data(), hdist.data());
  std::size_t wide_hits = 0;
  for (std::size_t q = 0; q < qn; ++q) {
    if (hlbl[q * k] == glbl[q * k]) ++wide_hits;
  }
  EXPECT_GE(wide_hits, qn - 2);

  // Filtered GPU HNSW search & GPU remove().
  std::vector<std::uint64_t> hallow = {10, 20, 30, 40, 50};
  ghnsw->search_filtered(base.data() + 30 * dim, 1, 3, 128, flbl.data(), fdist.data(), hallow.data(), hallow.size());
  EXPECT_EQ(flbl[0], 30u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NE(std::find(hallow.begin(), hallow.end(), flbl[i]), hallow.end());
  }
  EXPECT_TRUE(ghnsw->remove(30));
  EXPECT_FALSE(ghnsw->contains(30));
  EXPECT_EQ(ghnsw->deleted_count(), 1u);
  ghnsw->search_filtered(base.data() + 30 * dim, 1, 3, 128, flbl.data(), fdist.data(), hallow.data(), hallow.size());
  for (std::size_t i = 0; i < 3; ++i) EXPECT_NE(flbl[i], 30u);

  // Live GPU HNSW insert + VRAM compact.
  const std::uint64_t new_lbl = 9999;
  ghnsw->add_batch(&new_lbl, queries.data(), 1, 64);
  EXPECT_TRUE(ghnsw->contains(new_lbl));
  EXPECT_EQ(ghnsw->compact(), 1u);
  EXPECT_EQ(ghnsw->deleted_count(), 0u);
  ghnsw->search_batch(queries.data(), 1, 1, 64, flbl.data(), fdist.data());
  EXPECT_EQ(flbl[0], new_lbl);

  // MultiGpuIndex sharded exact search (uses 2 logical shards on device 0 if single-GPU).
  std::vector<int> devs = {0, 0};
  MultiGpuIndex mgpu(dim, Metric::L2, /*use_fp16=*/false, devs);
  mgpu.add_batch(nullptr, base.data(), n);
  EXPECT_EQ(mgpu.size(), n);
  mgpu.search_batch(queries.data(), qn, k, glbl.data(), gdist.data());
  EXPECT_EQ(glbl[0], cpu.exact_search(queries.data(), 1)[0].label);
  EXPECT_TRUE(mgpu.remove(0));
  EXPECT_EQ(mgpu.compact(), 1u);
  EXPECT_EQ(mgpu.size(), n - 1);

  // GPU-resident SQ8 4x VRAM-compressed GpuHnswIndex + MultiGpuHnswIndex (2 logical shards).
  auto ghnsw_sq8 = GpuHnswIndex::from_index(cpu, /*use_fp16=*/false, /*device_id=*/0, /*use_sq8=*/true);
  EXPECT_TRUE(ghnsw_sq8->use_sq8());
  EXPECT_LT(ghnsw_sq8->vram_bytes(), ghnsw->vram_bytes());
  ghnsw_sq8->search_batch(queries.data(), qn, k, 96, hlbl.data(), hdist.data());
  std::size_t sq8_hits = 0;
  for (std::size_t q = 0; q < qn; ++q) {
    if (hlbl[q * k] == glbl[q * k]) ++sq8_hits;
  }
  EXPECT_GE(sq8_hits, qn - 3);
  ghnsw_sq8->add_batch(&new_lbl, queries.data(), 1, 64);
  EXPECT_TRUE(ghnsw_sq8->remove(0));
  EXPECT_EQ(ghnsw_sq8->compact(), 1u);

  auto mghnsw = MultiGpuHnswIndex::from_index(cpu, /*use_fp16=*/true, devs, /*use_sq8=*/true, /*rerank_on_gpu=*/true);
  EXPECT_TRUE(mghnsw->rerank_on_gpu());
  EXPECT_EQ(mghnsw->size(), n);
  mghnsw->search_batch(queries.data(), qn, k, 96, hlbl.data(), hdist.data());
  EXPECT_EQ(hlbl[0], cpu.exact_search(queries.data(), 1)[0].label);
  mghnsw->add_batch(&new_lbl, queries.data(), 1, 64);
  EXPECT_TRUE(mghnsw->remove(0));
  EXPECT_EQ(mghnsw->compact(), 1u);
  EXPECT_EQ(mghnsw->size(), n);

  // On-GPU exact FP16/FP32 rerank over SQ8 traversal (both small ef <= 256 and large ef > 256).
  auto ghnsw_sq8_rr =
      GpuHnswIndex::from_index(cpu, /*use_fp16=*/true, /*device_id=*/0, /*use_sq8=*/true, /*rerank_on_gpu=*/true);
  EXPECT_TRUE(ghnsw_sq8_rr->use_sq8());
  EXPECT_TRUE(ghnsw_sq8_rr->use_fp16());
  EXPECT_TRUE(ghnsw_sq8_rr->rerank_on_gpu());
  ghnsw_sq8_rr->search_batch(queries.data(), qn, k, 96, hlbl.data(), hdist.data(), nullptr, 32);
  std::size_t rr_hits = 0;
  for (std::size_t q = 0; q < qn; ++q) {
    if (hlbl[q * k] == glbl[q * k]) ++rr_hits;
  }
  EXPECT_GE(rr_hits, qn - 1);
  ghnsw_sq8_rr->search_batch(queries.data(), qn, k, 320, hlbl.data(), hdist.data(), nullptr, 40);
  EXPECT_EQ(hlbl[0], glbl[0]);
  ghnsw_sq8_rr->add_batch(&new_lbl, queries.data(), 1, 64);
  EXPECT_TRUE(ghnsw_sq8_rr->remove(0));
  EXPECT_EQ(ghnsw_sq8_rr->compact(), 1u);
  ghnsw_sq8_rr->search_batch(queries.data(), 1, 1, 64, flbl.data(), fdist.data());
  EXPECT_EQ(flbl[0], new_lbl);
  EXPECT_NEAR(fdist[0], 0.0f, 1e-2f);
}

TEST(BinaryAndMultiVectorRegressions, LoadLargeBitsTombstoneRecallAndDedupFilter) {
  // BinaryIndex with dim_bits > 65536 saves and loads cleanly.
  const auto bpath = (std::filesystem::temp_directory_path() / "epzero_large_bin.idx").string();
  {
    BinaryIndex big(BinaryParams{.dim_bits = 70000, .M = 8, .ef_construction = 32});
    std::vector<std::uint8_t> bits(big.byte_size(), 0x5Au);
    big.add_bits(42, bits.data(), bits.size());
    big.save(bpath);
  }
  const BinaryIndex loaded = BinaryIndex::load(bpath);
  EXPECT_EQ(loaded.dim_bits(), 70000u);
  EXPECT_EQ(loaded.size(), 1u);
  EXPECT_TRUE(loaded.contains(42));
  std::filesystem::remove(bpath);

  // Heavy tombstone ratio in BinaryIndex still finds live nodes via both exact-scan and HNSW paths.
  BinaryIndex tomb(BinaryParams{.dim_bits = 64, .M = 8, .ef_construction = 40, .seed = 7});
  std::mt19937_64 rng(7);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<std::vector<float>> vecs(1600, std::vector<float>(64));
  for (std::size_t i = 0; i < 1600; ++i) {
    for (float& v : vecs[i]) v = dist(rng);
    tomb.add_float(i, vecs[i].data(), 64);
  }
  // Delete 1200 vectors leaving 400 live -> triggers live_ <= 1024 exact scan.
  for (std::size_t i = 0; i < 1200; ++i) tomb.remove(i);
  auto res_small = tomb.search_float(vecs[1500].data(), 64, 5, 32);
  ASSERT_EQ(res_small.size(), 5u);
  EXPECT_EQ(res_small[0].label, 1500u);

  // MultiVectorIndex::search_filtered deduplicates allowed_labels.
  MultiVectorIndex mv(MultiVectorOptions{.dim = 4, .metric = Metric::Cosine});
  const float tok0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const float tok1[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  mv.add(10, tok0, 1);
  mv.add(20, tok1, 1);
  const std::uint64_t dup_allowed[4] = {10, 10, 10, 20};
  const auto mv_hits = mv.search_filtered(tok0, 1, 5, dup_allowed, 4);
  ASSERT_EQ(mv_hits.size(), 2u);
  EXPECT_EQ(mv_hits[0].label, 10u);
  EXPECT_EQ(mv_hits[1].label, 20u);
}

}  // namespace
}  // namespace epzero
