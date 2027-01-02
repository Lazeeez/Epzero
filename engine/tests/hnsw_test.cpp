#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

#include "epzero/auto.h"
#include "epzero/brute_force.h"
#include "epzero/dataset.h"
#include "epzero/hnsw.h"
#include "epzero/parallel.h"
#include "../src/pca.h"
#include "../src/visited_pool.h"

namespace epzero {
namespace {

constexpr std::size_t kDim = 32;
constexpr std::size_t kBase = 5000;
constexpr std::size_t kQueries = 200;
constexpr std::size_t kK = 10;

HnswParams params_for(Metric metric, std::size_t max_elements = kBase) {
  HnswParams p;
  p.dim = kDim;
  p.metric = metric;
  p.max_elements = max_elements;
  p.M = 16;
  p.ef_construction = 100;
  return p;
}

double measure_recall(const HnswIndex& index, const SyntheticData& data, std::size_t ef, Metric metric,
                      std::size_t rerank = 0) {
  std::vector<std::vector<SearchResult>> results;
  for (std::size_t q = 0; q < data.queries.n; ++q) {
    results.push_back(index.search(data.queries.row(q), kK, {.ef = ef, .rerank = rerank}));
  }
  const auto truth = compute_ground_truth(data.base.data.data(), data.base.n, kDim, data.queries.data.data(),
                                          data.queries.n, kK, metric);
  return recall_at_k(results, truth, kK);
}

class HnswTest : public ::testing::Test {
 protected:
  void SetUp() override { data_ = make_clustered(kBase, kQueries, kDim, 50, 1); }
  SyntheticData data_;
};

TEST_F(HnswTest, HighRecallOnL2) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  EXPECT_EQ(index.size(), kBase);
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.95);
}

// Prefetching only changes when memory is read, never what a search returns.
TEST_F(HnswTest, PrefetchSettingsDontChangeResults) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  std::vector<std::vector<SearchResult>> before;
  for (std::size_t q = 0; q < kQueries; ++q) before.push_back(index.search(data_.queries.row(q), 10, {.ef = 64}));
  const auto [depth, lines] = index.tune_prefetch(data_.queries.row(0), 50);
  EXPECT_GE(lines, 1u);
  EXPECT_EQ(index.prefetch_settings(), std::make_pair(depth, lines));
  for (const auto& setting : {std::pair<std::size_t, std::size_t>{2, 4}, {1, 1}, {8, 2}, {depth, lines}}) {
    index.set_prefetch(setting.first, setting.second);
    for (std::size_t q = 0; q < kQueries; ++q) {
      const auto after = index.search(data_.queries.row(q), 10, {.ef = 64});
      ASSERT_EQ(after.size(), before[q].size());
      for (std::size_t i = 0; i < after.size(); ++i) EXPECT_EQ(after[i].label, before[q][i].label);
    }
  }
}

// A short patience stops early; an unbounded one is exactly the plain search.
TEST_F(HnswTest, PatienceStopsEarlyAndConvergesToThePlainSearch) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  double cost_patient = 0, cost_plain = 0;
  for (std::size_t q = 0; q < kQueries; ++q) {
    SearchStats plain_stats, patient_stats;
    const auto plain = index.search(data_.queries.row(q), 10, {.ef = 128, .stats = &plain_stats});
    const auto patient = index.search(data_.queries.row(q), 10, {.ef = 128, .patience = 4, .stats = &patient_stats});
    const auto unbounded = index.search(data_.queries.row(q), 10, {.ef = 128, .patience = 1u << 30});
    EXPECT_LE(patient.size(), 10u);
    EXPECT_LE(patient_stats.distance_computations, plain_stats.distance_computations);
    ASSERT_EQ(unbounded.size(), plain.size());
    for (std::size_t i = 0; i < plain.size(); ++i) EXPECT_EQ(unbounded[i].label, plain[i].label);
    cost_patient += static_cast<double>(patient_stats.distance_computations);
    cost_plain += static_cast<double>(plain_stats.distance_computations);
  }
  EXPECT_LT(cost_patient, 0.9 * cost_plain);
}

TEST_F(HnswTest, RecallImprovesWithEf) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const double low = measure_recall(index, data_, 10, Metric::L2);
  const double high = measure_recall(index, data_, 200, Metric::L2);
  EXPECT_GE(high, low);
  EXPECT_GE(high, 0.98);
}

TEST_F(HnswTest, CosineFindsItselfFirst) {
  HnswIndex index(params_for(Metric::Cosine));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < 100; ++i) {
    // Scaling must not matter for cosine.
    std::vector<float> scaled(data_.base.row(i), data_.base.row(i) + kDim);
    for (float& x : scaled) x *= 3.5f;
    const auto results = index.search(scaled.data(), 1, {.ef = 50});
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].label, i);
    EXPECT_NEAR(results[0].distance, 0.0f, 1e-4f);
  }
}

TEST_F(HnswTest, ResultsAreSortedAndBounded) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < 20; ++i) index.add(i, data_.base.row(i));
  const auto results = index.search(data_.queries.row(0), 50, {.ef = 64});
  ASSERT_EQ(results.size(), 20u);  // k larger than the index returns everything
  for (std::size_t i = 1; i < results.size(); ++i) EXPECT_LE(results[i - 1].distance, results[i].distance);
}

TEST(Hnsw, EmptyIndexAndZeroK) {
  HnswIndex index(params_for(Metric::L2, 10));
  const std::vector<float> q(kDim, 0.5f);
  EXPECT_TRUE(index.search(q.data(), 5).empty());
  EXPECT_EQ(index.max_level(), -1);
  index.add(7, q.data());
  EXPECT_TRUE(index.search(q.data(), 0).empty());
  const auto one = index.search(q.data(), 5);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].label, 7u);
}

TEST(Hnsw, RejectsDuplicatesAndOverflow) {
  HnswIndex index(params_for(Metric::L2, 2));
  const std::vector<float> v(kDim, 1.0f);
  index.add(1, v.data());
  EXPECT_THROW(index.add(1, v.data()), std::invalid_argument);
  index.add(2, v.data());
  EXPECT_THROW(index.add(3, v.data()), std::length_error);
}

TEST(Hnsw, RejectsInvalidParams) {
  HnswParams p = params_for(Metric::L2);
  p.dim = 0;
  EXPECT_THROW(HnswIndex{p}, std::invalid_argument);
  p = params_for(Metric::L2);
  p.M = 1;
  EXPECT_THROW(HnswIndex{p}, std::invalid_argument);
}

TEST_F(HnswTest, GraphInvariantsHold) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < kBase; ++i) {
    const int level = index.level_of(i);
    ASSERT_LE(level, index.max_level());
    for (int layer = 0; layer <= level; ++layer) {
      const auto links = index.neighbors_of(i, layer);
      EXPECT_LE(links.size(), layer == 0 ? 32u : 16u);
      for (std::uint64_t n : links) {
        EXPECT_NE(n, i) << "self loop";
        EXPECT_GE(index.level_of(n), layer) << "link to a node that does not exist on this layer";
      }
    }
  }
}

// extra_backlinks: right after an insertion, nodes the new node did not choose also link to it, and the
// graph invariants still hold.
TEST_F(HnswTest, ExtraBacklinksLinkNewNodesFromUnchosenCandidates) {
  HnswParams p = params_for(Metric::L2);
  p.extra_backlinks = 4;
  HnswIndex index(p);
  std::size_t checked = 0, unchosen = 0;
  for (std::size_t i = 0; i < kBase; ++i) {
    index.add(i, data_.base.row(i));
    if (i < 250 || i % 250 != 0) continue;
    const auto chosen = index.neighbors_of(i, 0);
    for (std::size_t j = 0; j < i; ++j) {
      const auto theirs = index.neighbors_of(j, 0);
      if (std::find(theirs.begin(), theirs.end(), i) == theirs.end()) continue;
      unchosen += std::find(chosen.begin(), chosen.end(), j) == chosen.end();
    }
    ++checked;
  }
  EXPECT_GE(static_cast<double>(unchosen) / static_cast<double>(checked), 3.5);
  for (std::size_t i = 0; i < kBase; ++i) {
    const auto links = index.neighbors_of(i, 0);
    EXPECT_LE(links.size(), 32u);
    EXPECT_EQ(std::find(links.begin(), links.end(), i), links.end()) << "self loop";
  }
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.95);
}

// Late insertions keep more incoming links with extra_backlinks than without it.
TEST_F(HnswTest, ExtraBacklinksRaiseTheInDegreeOfLateInsertions) {
  auto late_indegree = [&](std::size_t extra) {
    HnswParams p = params_for(Metric::L2);
    p.extra_backlinks = extra;
    HnswIndex index(p);
    for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
    std::vector<std::size_t> indegree(kBase, 0);
    for (std::size_t i = 0; i < kBase; ++i) {
      for (std::uint64_t n : index.neighbors_of(i, 0)) ++indegree[n];
    }
    double sum = 0;
    for (std::size_t i = kBase - kBase / 10; i < kBase; ++i) sum += static_cast<double>(indegree[i]);
    return sum / static_cast<double>(kBase / 10);
  };
  EXPECT_GT(late_indegree(4), late_indegree(0) + 1.0);
}

// refine_links(first): refining only the later half raises its in-degree and keeps recall.
TEST_F(HnswTest, RefiningRecentInsertionsRaisesTheirInDegree) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  auto late_indegree = [&] {
    std::vector<std::size_t> indegree(kBase, 0);
    for (std::size_t i = 0; i < kBase; ++i) {
      for (std::uint64_t n : index.neighbors_of(i, 0)) ++indegree[n];
    }
    double sum = 0;
    for (std::size_t i = kBase / 2; i < kBase; ++i) sum += static_cast<double>(indegree[i]);
    return sum / static_cast<double>(kBase / 2);
  };
  const double before = late_indegree();
  index.refine_links(2, 0, false, kBase / 2);
  EXPECT_GT(late_indegree(), before);
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.95);
  for (std::size_t i = 0; i < kBase; ++i) EXPECT_LE(index.neighbors_of(i, 0).size(), 32u);
}

// refine_links(first, around): the older nodes the new ones link to are refined too, and can then
// link to the new nodes, which raises the new nodes' in-degree beyond refining them alone.
TEST_F(HnswTest, RefiningAroundRecentInsertionsAlsoRefinesTheirOlderNeighbours) {
  HnswIndex plain(params_for(Metric::L2));
  HnswIndex around(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) {
    plain.add(i, data_.base.row(i));
    around.add(i, data_.base.row(i));
  }
  auto late_indegree = [&](const HnswIndex& index) {
    std::vector<std::size_t> indegree(kBase, 0);
    for (std::size_t i = 0; i < kBase; ++i) {
      for (std::uint64_t n : index.neighbors_of(i, 0)) ++indegree[n];
    }
    double sum = 0;
    for (std::size_t i = kBase / 2; i < kBase; ++i) sum += static_cast<double>(indegree[i]);
    return sum / static_cast<double>(kBase / 2);
  };
  EXPECT_EQ(plain.refine_links(1, 0, false, kBase / 2), kBase / 2);
  const std::size_t refined = around.refine_links(1, 0, false, kBase / 2, /*around=*/true);
  EXPECT_GT(refined, kBase / 2);
  EXPECT_LE(refined, kBase);
  EXPECT_GT(late_indegree(around), late_indegree(plain));
  EXPECT_GE(measure_recall(around, data_, 100, Metric::L2), 0.95);
  for (std::size_t i = 0; i < kBase; ++i) EXPECT_LE(around.neighbors_of(i, 0).size(), 32u);
  // first 0 refines every node either way.
  EXPECT_EQ(around.refine_links(1, 0, false, 0, true), kBase);
}

TEST_F(HnswTest, TraceDescendsLayersAndMatchesStats) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  SearchTrace trace;
  SearchStats stats;
  const auto results = index.search(data_.queries.row(0), kK, {.ef = 64, .stats = &stats, .trace = &trace});
  ASSERT_FALSE(trace.events.empty());
  EXPECT_EQ(trace.entry_layer, static_cast<std::uint32_t>(index.max_level()));
  for (std::size_t i = 1; i < trace.events.size(); ++i) {
    EXPECT_LE(trace.events[i].layer, trace.events[i - 1].layer) << "search must never climb back up";
  }
  EXPECT_EQ(trace.events.back().layer, 0u);
  // Every scored neighbor is one event; the entry point of each phase is scored but not an event.
  EXPECT_EQ(stats.distance_computations, trace.events.size() + 2);

  // Tracing must not change the answer.
  const auto untraced = index.search(data_.queries.row(0), kK, {.ef = 64});
  ASSERT_EQ(untraced.size(), results.size());
  for (std::size_t i = 0; i < results.size(); ++i) EXPECT_EQ(untraced[i].label, results[i].label);
}

TEST_F(HnswTest, ConcurrentInsertAndSearch) {
  HnswIndex index(params_for(Metric::L2));
  std::atomic<std::size_t> next{0};
  std::atomic<bool> done{false};
  std::vector<std::thread> writers;
  for (int t = 0; t < 8; ++t) {
    writers.emplace_back([&] {
      for (std::size_t i = next++; i < kBase; i = next++) index.add(i, data_.base.row(i));
    });
  }
  // Readers run while the graph is being built; they must never crash or see torn state.
  std::thread reader([&] {
    while (!done) (void)index.search(data_.queries.row(0), kK, {.ef = 32});
  });
  for (auto& w : writers) w.join();
  done = true;
  reader.join();

  EXPECT_EQ(index.size(), kBase);
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.95);
}

TEST_F(HnswTest, SaveLoadRoundTrip) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i * 10, data_.base.row(i));
  const auto path = (std::filesystem::temp_directory_path() / "epzero_roundtrip.idx").string();
  index.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);

  EXPECT_EQ(loaded->size(), index.size());
  EXPECT_EQ(loaded->max_level(), index.max_level());
  for (std::size_t q = 0; q < 50; ++q) {
    const auto a = index.search(data_.queries.row(q), kK, {.ef = 64});
    const auto b = loaded->search(data_.queries.row(q), kK, {.ef = 64});
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].label, b[i].label);
      EXPECT_EQ(a[i].distance, b[i].distance);
    }
  }
  EXPECT_THROW(loaded->add(0, data_.base.row(0)), std::invalid_argument);  // label map restored
}

TEST_F(HnswTest, GraphExportImportRoundTrip) {
  // Cosine, inserted on several threads so node ids differ from labels (the web demo's case).
  HnswIndex index(params_for(Metric::Cosine));
  std::vector<std::thread> workers;
  for (std::size_t t = 0; t < 4; ++t) {
    workers.emplace_back([&, t] {
      for (std::size_t i = t; i < kBase; i += 4) index.add(i, data_.base.row(i));
    });
  }
  for (auto& w : workers) w.join();

  const auto bytes = index.export_graph();
  EXPECT_LT(bytes.size(), kBase * kDim * sizeof(float));  // links only: smaller than the vectors alone
  const auto imported =
      HnswIndex::import_graph(params_for(Metric::Cosine), data_.base.data.data(), kBase, bytes.data(), bytes.size());
  EXPECT_EQ(imported->size(), index.size());
  EXPECT_EQ(imported->max_level(), index.max_level());
  for (std::size_t q = 0; q < 50; ++q) {
    const auto a = index.search(data_.queries.row(q), kK, {.ef = 64});
    const auto b = imported->search(data_.queries.row(q), kK, {.ef = 64});
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].label, b[i].label);
      EXPECT_EQ(a[i].distance, b[i].distance);
    }
  }
  EXPECT_THROW(imported->add(0, data_.base.row(0)), std::invalid_argument);  // label map restored
}

TEST_F(HnswTest, GraphImportRejectsCorruptOrMismatchedInput) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  auto bytes = index.export_graph();
  const float* vectors = data_.base.data.data();

  auto truncated = bytes;
  truncated.pop_back();
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::L2), vectors, kBase, truncated.data(), truncated.size()),
               std::runtime_error);
  auto garbage = bytes;
  garbage[0] = 'X';
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::L2), vectors, kBase, garbage.data(), garbage.size()),
               std::runtime_error);
  // Every link must point at a loaded node: overwrite the tail (links) with 0xff.
  auto bad_links = bytes;
  for (std::size_t i = bad_links.size() - 64; i < bad_links.size(); ++i) bad_links[i] = 0xff;
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::L2), vectors, kBase, bad_links.data(), bad_links.size()),
               std::runtime_error);
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::Cosine), vectors, kBase, bytes.data(), bytes.size()),
               std::runtime_error);  // built for L2
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::L2), vectors, kBase - 1, bytes.data(), bytes.size()),
               std::runtime_error);  // fewer vectors than nodes
}

// Found by fuzzing: an upper-layer link to a node that only exists on layer 0. A search following
// it would read that node's (non-existent) upper-layer list.
TEST_F(HnswTest, GraphImportRejectsLinksToNodesNotOnThatLayer) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  auto bytes = index.export_graph();
  // export_graph's layout: a 57-byte header, then per node its label (u64), level (i8) and, for
  // each of its layers, a u8 link count and that many u16 links (fewer than 65,536 nodes).
  std::size_t pos = 57;
  std::size_t upper_link = 0;  // offset of a layer-1 link
  std::vector<int> levels;
  for (std::size_t id = 0; id < kBase; ++id) {
    pos += 8;
    const int level = static_cast<std::int8_t>(bytes[pos++]);
    levels.push_back(level);
    for (int layer = 0; layer <= level; ++layer) {
      const std::size_t count = bytes[pos++];
      if (layer == 1 && count > 0 && upper_link == 0) upper_link = pos;
      pos += 2 * count;
    }
  }
  ASSERT_EQ(pos, bytes.size());
  ASSERT_NE(upper_link, 0u);
  const auto base_only = static_cast<std::uint16_t>(std::find(levels.begin(), levels.end(), 0) - levels.begin());
  bytes[upper_link] = static_cast<std::uint8_t>(base_only & 0xff);
  bytes[upper_link + 1] = static_cast<std::uint8_t>(base_only >> 8);
  EXPECT_THROW(HnswIndex::import_graph(params_for(Metric::L2), data_.base.data.data(), kBase, bytes.data(), bytes.size()),
               std::runtime_error);
}

TEST_F(HnswTest, LoadRespectsAMemoryLimit) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < 100; ++i) index.add(i, data_.base.row(i));
  const auto path = (std::filesystem::temp_directory_path() / "epzero_limit.idx").string();
  index.save(path);
  // The index was made with room for kBase vectors: what loading it would allocate.
  const std::size_t needed = HnswIndex::estimated_bytes(params_for(Metric::L2));
  EXPECT_THROW(HnswIndex::load(path, needed / 2), std::runtime_error);
  EXPECT_EQ(HnswIndex::load(path, needed)->size(), 100u);
  EXPECT_EQ(HnswIndex::load(path)->size(), 100u);  // no limit
  std::filesystem::remove(path);
}

// ---------- SQ8 quantization ----------

HnswParams sq8_params(Metric metric, bool keep_vectors, std::size_t max_elements = kBase) {
  HnswParams p = params_for(metric, max_elements);
  p.quantization = Quantization::SQ8;
  p.keep_vectors = keep_vectors;
  return p;
}

TEST_F(HnswTest, Sq8RequiresTraining) {
  HnswIndex index(sq8_params(Metric::L2, true));
  EXPECT_FALSE(index.trained());
  EXPECT_THROW(index.add(0, data_.base.row(0)), std::logic_error);
  index.train(data_.base.data.data(), 500);
  EXPECT_TRUE(index.trained());
  index.add(0, data_.base.row(0));
  EXPECT_THROW(index.train(data_.base.data.data(), 500), std::logic_error);  // only before adds
}

TEST_F(HnswTest, Sq8WithRerankKeepsHighRecall) {
  HnswIndex index(sq8_params(Metric::L2, true));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.95);
  // Re-ranked distances are exact.
  const auto results = index.search(data_.queries.row(0), kK, {.ef = 100});
  const auto exact = brute_force_search(data_.base.data.data(), kBase, kDim, data_.queries.row(0), 1, Metric::L2);
  EXPECT_EQ(results[0].label, exact[0].label);
  EXPECT_NEAR(results[0].distance, exact[0].distance, 1e-3f);
}

TEST_F(HnswTest, Sq8WithoutVectorsStillSearchesWell) {
  HnswIndex index(sq8_params(Metric::L2, false));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.85);
  HnswIndex full(params_for(Metric::L2));
  EXPECT_LT(index.memory_bytes(), full.memory_bytes());
}

TEST_F(HnswTest, Sq8CosineFindsItself) {
  HnswIndex index(sq8_params(Metric::Cosine, true));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < 50; ++i) {
    EXPECT_EQ(index.search(data_.base.row(i), 1, {.ef = 64})[0].label, i);
  }
}

TEST_F(HnswTest, Sq8SaveLoadRoundTrip) {
  HnswIndex index(sq8_params(Metric::L2, true));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const auto path = (std::filesystem::temp_directory_path() / "epzero_sq8.idx").string();
  index.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded->params().quantization, Quantization::SQ8);
  for (std::size_t q = 0; q < 50; ++q) {
    const auto a = index.search(data_.queries.row(q), kK, {.ef = 64});
    const auto b = loaded->search(data_.queries.row(q), kK, {.ef = 64});
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].label, b[i].label);
  }
}

// ---------- RaBitQ quantization ----------

HnswParams rabitq_params(Metric metric, std::size_t max_elements = kBase) {
  HnswParams p = params_for(metric, max_elements);
  p.quantization = Quantization::RaBitQ;
  return p;
}

TEST_F(HnswTest, NavDimWalksOnFewerCodesAndKeepsRecall) {
  HnswParams p = sq8_params(Metric::L2, true);
  p.nav_dim = kDim / 2;
  HnswIndex index(p);
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  // This data has no low-dimensional structure, so half the dimensions need a wide re-rank.
  EXPECT_GE(measure_recall(index, data_, 200, Metric::L2, 200), 0.9);
  // The re-ranked distances are exact.
  const auto results = index.search(data_.queries.row(0), kK, {.ef = 200, .rerank = 100});
  const auto exact = brute_force_search(data_.base.data.data(), kBase, kDim, data_.queries.row(0), 1, Metric::L2);
  EXPECT_EQ(results[0].label, exact[0].label);
  EXPECT_NEAR(results[0].distance, exact[0].distance, 1e-3f);
}

TEST_F(HnswTest, NavDimSaveLoadAndCompaction) {
  HnswParams p = sq8_params(Metric::Cosine, true);
  p.nav_dim = kDim / 2;
  HnswIndex index(p);
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const auto path = (std::filesystem::temp_directory_path() / "epzero_nav.idx").string();
  index.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded->params().nav_dim, p.nav_dim);
  const auto compacted = index.compacted(1);
  for (std::size_t q = 0; q < 20; ++q) {
    const auto before = index.search(data_.queries.row(q), kK, {.ef = 64});
    const auto after = loaded->search(data_.queries.row(q), kK, {.ef = 64});
    ASSERT_EQ(before.size(), after.size());
    for (std::size_t i = 0; i < before.size(); ++i) EXPECT_EQ(before[i].label, after[i].label);
    EXPECT_EQ(compacted->search(data_.queries.row(q), 1, {.ef = 64}).size(), 1u);
  }
}

// Gaussian rows whose variance falls geometrically along the axes (a steep spectrum, like embeddings'),
// and queries from the same distribution.
SyntheticData make_steep(std::size_t n, std::size_t queries, std::size_t dim, double decay, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal;
  const auto fill = [&](Dataset& out, std::size_t rows) {
    out.n = rows;
    out.dim = dim;
    out.data.resize(rows * dim);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t d = 0; d < dim; ++d) out.data[r * dim + d] = normal(rng) * static_cast<float>(std::pow(decay, d));
    }
  };
  SyntheticData data;
  fill(data.base, n);
  fill(data.queries, queries);
  return data;
}

TEST(Pca, RotateKeepsTheSubspaceAndOrthonormality) {
  constexpr std::size_t k = 12, dim = 40;
  const auto data = make_steep(2000, 1, dim, 0.9, 5);
  const auto rows = [&](std::size_t i, float* out) { std::copy_n(data.base.row(i), dim, out); };
  const auto basis = pca::top_directions(rows, data.base.n, dim, k, 7);
  const auto turned = pca::rotate(basis, k, dim, 7);
  ASSERT_EQ(turned.size(), basis.size());
  double moved = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      double dot = 0.0;
      for (std::size_t d = 0; d < dim; ++d) dot += double(turned[i * dim + d]) * turned[j * dim + d];
      EXPECT_NEAR(dot, i == j ? 1.0 : 0.0, 1e-5);
    }
    // Each rotated row lies in the original subspace: projecting it there loses nothing.
    for (std::size_t d = 0; d < dim; ++d) {
      double back = 0.0;
      for (std::size_t r = 0; r < k; ++r) {
        double c = 0.0;
        for (std::size_t e = 0; e < dim; ++e) c += double(basis[r * dim + e]) * turned[i * dim + e];
        back += c * basis[r * dim + d];
      }
      moved += std::abs(back - turned[i * dim + d]);
    }
  }
  EXPECT_LT(moved, 1e-3);
  EXPECT_EQ(turned, pca::rotate(basis, k, dim, 7));  // fixed by the seed
  EXPECT_NE(turned, pca::rotate(basis, k, dim, 8));
}

TEST(Hnsw, NavRotateRanksBetterOnFourBitCodesAndSurvivesSaveLoad) {
  constexpr std::size_t dim = 96, n = 4000, nav = 48;
  const auto data = make_steep(n, 200, dim, 0.93, 11);
  const auto truth = compute_ground_truth(data.base.data.data(), n, dim, data.queries.data.data(), data.queries.n, kK, Metric::L2);
  const auto path = (std::filesystem::temp_directory_path() / "epzero_nav_rotate.idx").string();
  double recall_of[2] = {0.0, 0.0};
  for (const bool rotate : {false, true}) {
    HnswParams p;
    p.dim = dim;
    p.max_elements = n;
    p.ef_construction = 100;
    p.quantization = Quantization::SQ8;
    p.nav_dim = nav;
    p.nav_rotate = rotate;
    p.code_bits = 4;
    HnswIndex index(p);
    index.train(data.base.data.data(), n);
    for (std::size_t i = 0; i < n; ++i) index.add(i, data.base.row(i));
    // The walk alone (re-ranking only k candidates) shows how well the codes rank.
    std::vector<std::vector<SearchResult>> results;
    for (std::size_t q = 0; q < data.queries.n; ++q) results.push_back(index.search(data.queries.row(q), kK, {.ef = 64, .rerank = kK}));
    recall_of[rotate] = recall_at_k(results, truth, kK);
    index.save(path);
    const auto loaded = HnswIndex::load(path);
    std::filesystem::remove(path);
    EXPECT_EQ(loaded->nav_basis(), index.nav_basis());
    for (std::size_t q = 0; q < 20; ++q) {
      const auto a = index.search(data.queries.row(q), kK, {.ef = 64});
      const auto b = loaded->search(data.queries.row(q), kK, {.ef = 64});
      ASSERT_EQ(a.size(), b.size());
      for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].label, b[i].label);
    }
  }
  ::testing::Test::RecordProperty("recall_plain", std::to_string(recall_of[0]));
  ::testing::Test::RecordProperty("recall_rotated", std::to_string(recall_of[1]));
  EXPECT_GT(recall_of[1], recall_of[0] + 0.02) << "plain " << recall_of[0] << ", rotated " << recall_of[1];
}

TEST_F(HnswTest, NavDimRejectsUnusableSettings) {
  HnswParams p = sq8_params(Metric::L2, true);
  p.nav_dim = kDim;
  EXPECT_THROW(HnswIndex{p}, std::invalid_argument);
  p = sq8_params(Metric::L2, false);
  p.nav_dim = kDim / 2;
  EXPECT_THROW(HnswIndex{p}, std::invalid_argument);
  p = params_for(Metric::L2);
  p.nav_dim = kDim / 2;
  EXPECT_THROW(HnswIndex{p}, std::invalid_argument);
}

TEST_F(HnswTest, FillLinksUsesTheFreeSlots) {
  const auto average_degree = [&](const HnswIndex& index) {
    std::size_t links = 0;
    for (std::size_t i = 0; i < kBase; ++i) links += index.neighbors_of(i, 0).size();
    return static_cast<double>(links) / kBase;
  };
  HnswIndex plain(params_for(Metric::L2));
  HnswParams p = params_for(Metric::L2);
  p.fill_links = true;
  HnswIndex filled(p);
  for (std::size_t i = 0; i < kBase; ++i) {
    plain.add(i, data_.base.row(i));
    filled.add(i, data_.base.row(i));
  }
  EXPECT_GT(average_degree(filled), average_degree(plain));
  EXPECT_GE(measure_recall(filled, data_, 100, Metric::L2), 0.9);
}

TEST_F(HnswTest, FillFreeLinksKeepsListsValid) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const double before = measure_recall(index, data_, 40, Metric::L2);
  EXPECT_GT(index.fill_free_links(2), 0u);
  EXPECT_GE(measure_recall(index, data_, 40, Metric::L2), before);
  for (std::size_t i = 0; i < kBase; ++i) {
    auto links = index.neighbors_of(i, 0);
    EXPECT_LE(links.size(), 32u);
    std::sort(links.begin(), links.end());
    EXPECT_EQ(std::adjacent_find(links.begin(), links.end()), links.end());
    EXPECT_FALSE(std::binary_search(links.begin(), links.end(), i));
  }
}

TEST_F(HnswTest, RefineLinksRaisesRecallAndKeepsListsValid) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const double before = measure_recall(index, data_, 20, Metric::L2);
  index.refine_links(2);
  EXPECT_GE(measure_recall(index, data_, 20, Metric::L2), before);
  for (std::size_t i = 0; i < kBase; ++i) {
    auto links = index.neighbors_of(i, 0);
    EXPECT_LE(links.size(), 32u);
    std::sort(links.begin(), links.end());
    EXPECT_EQ(std::adjacent_find(links.begin(), links.end()), links.end());
    EXPECT_FALSE(std::binary_search(links.begin(), links.end(), i));
  }
}

TEST_F(HnswTest, RerankStopScoresFewerAndKeepsTheResults) {
  HnswIndex index(sq8_params(Metric::L2, true));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  std::size_t full = 0;
  std::size_t stopped = 0;
  std::size_t same = 0;
  for (std::size_t q = 0; q < kQueries; ++q) {
    SearchStats a;
    SearchStats b;
    const auto all = index.search(data_.queries.row(q), kK, {.ef = 200, .rerank = 200, .stats = &a});
    const auto some = index.search(data_.queries.row(q), kK, {.ef = 200, .rerank = 200, .rerank_z = 3.0f, .stats = &b});
    ASSERT_EQ(some.size(), kK);
    for (std::size_t i = 1; i < kK; ++i) EXPECT_LE(some[i - 1].distance, some[i].distance);
    full += a.full_distance_computations;
    stopped += b.full_distance_computations;
    for (const auto& r : some) {
      same += std::any_of(all.begin(), all.end(), [&](const SearchResult& x) { return x.label == r.label; });
    }
  }
  EXPECT_LT(stopped, full);
  EXPECT_GE(static_cast<double>(same) / static_cast<double>(kQueries * kK), 0.97);
}

// With the early stop on, the re-rank's cap is max(rerank, ef), not rerank: a z so large that it never
// stops re-scores the whole beam, and without it the re-rank stays at `rerank`.
TEST_F(HnswTest, RerankStopCapsAtTheBeamWidth) {
  HnswIndex index(sq8_params(Metric::L2, true));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t q = 0; q < 5; ++q) {
    SearchStats fixed;
    SearchStats stopping;
    index.search(data_.queries.row(q), kK, {.ef = 200, .rerank = 15, .stats = &fixed});
    index.search(data_.queries.row(q), kK, {.ef = 200, .rerank = 15, .rerank_z = 1e5f, .stats = &stopping});
    // The same walk in both searches; only the re-rank differs: 200 candidates against 15.
    EXPECT_EQ(fixed.full_distance_computations, 15u);
    EXPECT_EQ(stopping.full_distance_computations, 200u);
    EXPECT_EQ(stopping.full_distance_computations - fixed.full_distance_computations, 200u - 15u);
  }
}

TEST_F(HnswTest, FastBuildKeepsRecall) {
  HnswParams p = sq8_params(Metric::L2, true);
  p.fast_build = true;
  HnswIndex index(p);
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  EXPECT_GE(measure_recall(index, data_, 100, Metric::L2), 0.9);
  HnswParams unquantized = params_for(Metric::L2);
  unquantized.fast_build = true;
  EXPECT_THROW(HnswIndex{unquantized}, std::invalid_argument);
}

TEST_F(HnswTest, RabitqRequiresTrainingAndFullVectors) {
  HnswIndex index(rabitq_params(Metric::L2));
  EXPECT_FALSE(index.trained());
  EXPECT_THROW(index.add(0, data_.base.row(0)), std::logic_error);
  index.train(data_.base.data.data(), 500);
  EXPECT_TRUE(index.trained());
  index.add(0, data_.base.row(0));
  HnswParams without = rabitq_params(Metric::L2);
  without.keep_vectors = false;
  EXPECT_THROW(HnswIndex{without}, std::invalid_argument);
}

// The estimator is unbiased: averaged over many pairs, estimated distances track the true ones.
TEST_F(HnswTest, RabitqEstimatesDistances) {
  HnswIndex index(rabitq_params(Metric::L2));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  // With re-ranking off (rerank = k), the top result's distance is still re-scored exactly, so
  // compare the beam's order instead: the exact nearest neighbour is among RaBitQ's top 10.
  std::size_t hits = 0;
  for (std::size_t q = 0; q < kQueries; ++q) {
    const auto exact = brute_force_search(data_.base.data.data(), kBase, kDim, data_.queries.row(q), 1, Metric::L2);
    for (const auto& r : index.search(data_.queries.row(q), 10, {.ef = 100})) hits += r.label == exact[0].label;
  }
  EXPECT_GE(static_cast<double>(hits) / kQueries, 0.97);
}

TEST_F(HnswTest, RabitqWithRerankKeepsHighRecall) {
  for (const Metric metric : {Metric::L2, Metric::InnerProduct}) {
    HnswIndex index(rabitq_params(metric));
    index.train(data_.base.data.data(), kBase);
    for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
    EXPECT_GE(measure_recall(index, data_, 160, metric), 0.95) << to_string(metric);
  }
  {
    // Cosine (the ground-truth helper wants normalized data, so check that vectors find themselves).
    HnswIndex index(rabitq_params(Metric::Cosine));
    index.train(data_.base.data.data(), kBase);
    for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
    for (std::size_t i = 0; i < 100; ++i) EXPECT_EQ(index.search(data_.base.row(i), 1, {.ef = 64})[0].label, i);
  }
  // Re-ranked distances are exact.
  HnswIndex index(rabitq_params(Metric::L2));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const auto results = index.search(data_.queries.row(0), kK, {.ef = 100});
  const auto exact = brute_force_search(data_.base.data.data(), kBase, kDim, data_.queries.row(0), 1, Metric::L2);
  EXPECT_EQ(results[0].label, exact[0].label);
  EXPECT_NEAR(results[0].distance, exact[0].distance, 1e-3f);
}

TEST_F(HnswTest, RabitqSaveLoadAndCompaction) {
  HnswIndex index(rabitq_params(Metric::Cosine));
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < kBase; i += 4) index.remove(i);
  const auto path = (std::filesystem::temp_directory_path() / "epzero_rabitq.idx").string();
  index.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded->params().quantization, Quantization::RaBitQ);
  for (std::size_t q = 0; q < 50; ++q) {
    const auto a = index.search(data_.queries.row(q), kK, {.ef = 64});
    const auto b = loaded->search(data_.queries.row(q), kK, {.ef = 64});
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].label, b[i].label);
  }
  const auto compact = loaded->compacted(4);
  EXPECT_EQ(compact->size(), kBase - kBase / 4);
  for (std::size_t i = 1; i < 60; i += 4) EXPECT_EQ(compact->search(data_.base.row(i), 1, {.ef = 64})[0].label, i);
}

// ---------- Deletes ----------

TEST_F(HnswTest, RemovedLabelsAreNeverReturned) {
  HnswIndex index(params_for(Metric::L2, kBase + 10));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  // Delete every third vector, then check results against exact search over the survivors.
  std::vector<float> live;
  std::vector<std::uint64_t> live_labels;
  for (std::size_t i = 0; i < kBase; ++i) {
    if (i % 3 == 0) {
      EXPECT_TRUE(index.remove(i));
    } else {
      live.insert(live.end(), data_.base.row(i), data_.base.row(i) + kDim);
      live_labels.push_back(i);
    }
  }
  EXPECT_FALSE(index.remove(0));  // already gone
  EXPECT_FALSE(index.contains(0));
  EXPECT_EQ(index.live_count(), live_labels.size());

  std::vector<std::vector<SearchResult>> results;
  std::vector<std::vector<std::uint32_t>> truth;
  for (std::size_t q = 0; q < kQueries; ++q) {
    auto r = index.search(data_.queries.row(q), kK, {.ef = 100});
    ASSERT_EQ(r.size(), kK);
    for (const auto& hit : r) EXPECT_NE(hit.label % 3, 0u) << "deleted label returned";
    results.push_back(std::move(r));
    std::vector<std::uint32_t> t;
    for (const auto& e : brute_force_search(live.data(), live_labels.size(), kDim, data_.queries.row(q), kK, Metric::L2)) {
      t.push_back(static_cast<std::uint32_t>(live_labels[e.label]));
    }
    truth.push_back(std::move(t));
  }
  EXPECT_GE(recall_at_k(results, truth, kK), 0.95);

  // A removed label can be inserted again (as a new node).
  index.add(0, data_.base.row(0));
  EXPECT_EQ(index.search(data_.base.row(0), 1, {.ef = 64})[0].label, 0u);
}

// Regression (found by LangChain's vector-store test suite): with every node deleted, new nodes
// found no live neighbour to link to and were unreachable, so every search came back empty.
TEST_F(HnswTest, InsertsAfterDeletingEverythingAreFound) {
  HnswIndex index(params_for(Metric::L2, 2 * kBase));
  const std::size_t n = 200;
  for (std::size_t i = 0; i < n; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < n; ++i) ASSERT_TRUE(index.remove(i));
  for (std::size_t i = 0; i < n; ++i) index.add(n + i, data_.base.row(n + i));
  std::size_t found = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto hits = index.search(data_.base.row(n + i), 1, {.ef = 64});
    ASSERT_FALSE(hits.empty());
    EXPECT_GE(hits[0].label, n) << "deleted label returned";
    found += hits[0].label == n + i;
  }
  EXPECT_GE(found, n * 95 / 100);
}

TEST_F(HnswTest, TombstonesSurviveSaveAndCompaction) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < kBase; i += 2) index.remove(i);

  const auto path = (std::filesystem::temp_directory_path() / "epzero_tombstones.idx").string();
  index.save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded->deleted_count(), index.deleted_count());
  EXPECT_FALSE(loaded->contains(0));
  EXPECT_TRUE(loaded->contains(1));

  const auto compact = loaded->compacted(4);
  EXPECT_EQ(compact->size(), kBase / 2);
  EXPECT_EQ(compact->deleted_count(), 0u);
  for (std::size_t q = 0; q < 20; ++q) {
    for (const auto& hit : compact->search(data_.queries.row(q), kK, {.ef = 64})) EXPECT_EQ(hit.label % 2, 1u);
  }
}

TEST_F(HnswTest, ConcurrentInsertRemoveAndSearch) {
  HnswIndex index(params_for(Metric::L2));
  std::atomic<std::size_t> next{0};
  std::atomic<bool> done{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 6; ++t) {
    threads.emplace_back([&] {
      for (std::size_t i = next++; i < kBase; i = next++) {
        index.add(i, data_.base.row(i));
        if (i % 5 == 0 && i > 0) index.remove(i - 1);
      }
    });
  }
  std::thread reader([&] {
    while (!done) {
      for (const auto& hit : index.search(data_.queries.row(0), kK, {.ef = 32})) (void)hit;
    }
  });
  for (auto& t : threads) t.join();
  done = true;
  reader.join();
  EXPECT_EQ(index.size(), kBase);
  EXPECT_GT(index.deleted_count(), 0u);
  for (const auto& hit : index.search(data_.queries.row(1), kK, {.ef = 64})) EXPECT_TRUE(index.contains(hit.label));
}

// ---------------------------------------------------------------------------------------------
// Filtered search

// Exact top-k among the allowed labels, by brute force over just those rows.
std::vector<std::vector<std::uint32_t>> filtered_truth(const SyntheticData& data, const std::vector<std::uint64_t>& allowed,
                                                       Metric metric) {
  std::vector<float> rows;
  for (const auto label : allowed) rows.insert(rows.end(), data.base.row(label), data.base.row(label) + kDim);
  std::vector<std::vector<std::uint32_t>> truth;
  for (std::size_t q = 0; q < data.queries.n; ++q) {
    std::vector<std::uint32_t> t;
    for (const auto& e : brute_force_search(rows.data(), allowed.size(), kDim, data.queries.row(q), kK, metric)) {
      t.push_back(static_cast<std::uint32_t>(allowed[e.label]));
    }
    truth.push_back(std::move(t));
  }
  return truth;
}

// Runs every query under `strategy`, checks that only allowed labels come back, and returns recall.
double filtered_recall(const HnswIndex& index, const SyntheticData& data, const SearchFilter& filter,
                       const std::vector<std::uint64_t>& allowed, FilterStrategy strategy, std::size_t ef,
                       FilterStrategy* used = nullptr) {
  std::vector<bool> is_allowed(kBase, false);
  for (const auto label : allowed) is_allowed[label] = true;
  std::vector<std::vector<SearchResult>> results;
  for (std::size_t q = 0; q < data.queries.n; ++q) {
    SearchStats stats;
    auto r = index.search(data.queries.row(q), kK, {.ef = ef, .stats = &stats, .filter = &filter, .strategy = strategy});
    for (const auto& hit : r) EXPECT_TRUE(is_allowed[hit.label]) << "label " << hit.label << " is filtered out";
    if (used != nullptr) *used = stats.strategy;
    results.push_back(std::move(r));
  }
  return recall_at_k(results, filtered_truth(data, allowed, Metric::L2), kK);
}

std::vector<std::uint64_t> labels_where(const std::function<bool(std::uint64_t)>& keep) {
  std::vector<std::uint64_t> out;
  for (std::uint64_t i = 0; i < kBase; ++i) {
    if (keep(i)) out.push_back(i);
  }
  return out;
}

TEST_F(HnswTest, SparseFiltersAreBoundToTheirOriginalGraph) {
  HnswIndex index(params_for(Metric::L2, kBase + 1));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const std::uint64_t ids[]{15, 23, 23, 2, kBase + 1};
  const auto filter = index.make_filter(ids, 5);
  ASSERT_EQ(filter.allowed(), 3u);
  const float* q = data_.base.row(23);
  for (auto strategy : {FilterStrategy::Exact, FilterStrategy::Inline, FilterStrategy::TwoHop}) {
    const auto hits = index.search(q, 3, {.ef = 100, .filter = &filter, .strategy = strategy});
    for (auto hit : hits) EXPECT_TRUE(hit.label == 15 || hit.label == 23 || hit.label == 2);
  }
  ASSERT_TRUE(index.remove(23));
  index.add(23, q);
  EXPECT_EQ(index.exact_search(q, 3, &filter).size(), 2u);
  auto new_index = index.compacted(2);
  EXPECT_THROW(new_index->search(q, 3, {.filter = &filter}), std::invalid_argument);
  EXPECT_THROW(new_index->exact_search(q, 3, &filter), std::invalid_argument);
  EXPECT_THROW(new_index->explain(q, 3, 23, {.filter = &filter}), std::invalid_argument);
  auto rebuilt = new_index->make_filter(ids, 5);
  EXPECT_EQ(new_index->search(q, 3, {.filter = &rebuilt}).size(), 3u);
}

TEST_F(HnswTest, FilteredSearchHonorsTheFilterUnderEveryStrategy) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  // 50% and 10% of the labels, uncorrelated with position in the vector space.
  for (const std::uint64_t every : {2u, 10u}) {
    const auto allowed = labels_where([&](std::uint64_t l) { return (l * 7919) % every == 0; });
    const SearchFilter filter = index.make_filter([&](std::uint64_t l) { return (l * 7919) % every == 0; });
    ASSERT_EQ(filter.allowed(), allowed.size());
    EXPECT_NEAR(filter.selectivity(), 1.0 / every, 0.01);
    EXPECT_DOUBLE_EQ(filtered_recall(index, data_, filter, allowed, FilterStrategy::Exact, 100), 1.0);
    EXPECT_GE(filtered_recall(index, data_, filter, allowed, FilterStrategy::Inline, 100), 0.95) << "1/" << every;
    EXPECT_GE(filtered_recall(index, data_, filter, allowed, FilterStrategy::TwoHop, 100), 0.95) << "1/" << every;
    EXPECT_GE(filtered_recall(index, data_, filter, allowed, FilterStrategy::Auto, 100), 0.95) << "1/" << every;
  }
}

TEST_F(HnswTest, AutoPicksAStrategyBySelectivity) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  FilterStrategy used = FilterStrategy::Auto;
  // A handful of labels: scoring them outright is exact and cheapest.
  const auto few = labels_where([](std::uint64_t l) { return l % 250 == 3; });
  filtered_recall(index, data_, index.make_filter(few.data(), few.size()), few, FilterStrategy::Auto, 10, &used);
  EXPECT_EQ(used, FilterStrategy::Exact);
  // Most labels pass: walk the graph and skip the excluded ones.
  const auto most = labels_where([](std::uint64_t l) { return l % 5 != 0; });
  filtered_recall(index, data_, index.make_filter(most.data(), most.size()), most, FilterStrategy::Auto, 10, &used);
  EXPECT_EQ(used, FilterStrategy::Inline);
  // In between (and too many to scan at this ef): the two-hop walk.
  const auto some = labels_where([](std::uint64_t l) { return l % 5 == 0; });
  filtered_recall(index, data_, index.make_filter(some.data(), some.size()), some, FilterStrategy::Auto, 10, &used);
  EXPECT_EQ(used, FilterStrategy::TwoHop);
}

TEST_F(HnswTest, FilterEdgeCases) {
  HnswIndex index(params_for(Metric::L2, kBase + 10));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const float* q = data_.queries.row(0);

  // Nothing allowed: no results, under any strategy.
  const SearchFilter none = index.make_filter([](std::uint64_t) { return false; });
  EXPECT_EQ(none.allowed(), 0u);
  for (const auto strategy : {FilterStrategy::Auto, FilterStrategy::Exact, FilterStrategy::Inline, FilterStrategy::TwoHop}) {
    EXPECT_TRUE(index.search(q, kK, {.ef = 50, .filter = &none, .strategy = strategy}).empty());
  }

  // Fewer allowed than k: all of them come back, closest first.
  const std::vector<std::uint64_t> three = {11, 4000, 2500, 11, 999999};  // a duplicate and an unknown label
  const SearchFilter small = index.make_filter(three.data(), three.size());
  EXPECT_EQ(small.allowed(), 3u);
  const auto r = index.search(q, kK, {.ef = 50, .filter = &small});
  ASSERT_EQ(r.size(), 3u);
  EXPECT_LE(r[0].distance, r[1].distance);
  EXPECT_LE(r[1].distance, r[2].distance);

  // Removed labels are not allowed, even if the filter names them.
  index.remove(4000);
  const SearchFilter after = index.make_filter(three.data(), three.size());
  EXPECT_EQ(after.allowed(), 2u);
  for (const auto& hit : index.search(q, kK, {.ef = 50, .filter = &after})) EXPECT_NE(hit.label, 4000u);
  // ...and a filter made before the removal still never returns it.
  for (const auto strategy : {FilterStrategy::Exact, FilterStrategy::Inline, FilterStrategy::TwoHop}) {
    for (const auto& hit : index.search(q, kK, {.ef = 50, .filter = &small, .strategy = strategy})) {
      EXPECT_NE(hit.label, 4000u);
    }
  }
  // Nodes added after the filter was made are not allowed by it.
  index.add(kBase + 1, data_.queries.row(0));
  for (const auto& hit : index.search(q, kK, {.ef = 50, .filter = &small})) EXPECT_NE(hit.label, kBase + 1);
}

TEST_F(HnswTest, FilteredSearchWorksWithSq8) {
  HnswParams p = params_for(Metric::L2);
  p.quantization = Quantization::SQ8;
  HnswIndex index(p);
  index.train(data_.base.data.data(), kBase);
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  const auto allowed = labels_where([](std::uint64_t l) { return l % 4 == 1; });
  const SearchFilter filter = index.make_filter(allowed.data(), allowed.size());
  for (const auto strategy : {FilterStrategy::Exact, FilterStrategy::Inline, FilterStrategy::TwoHop}) {
    EXPECT_GE(filtered_recall(index, data_, filter, allowed, strategy, 100), 0.93) << to_string(strategy);
  }
}

TEST(Hnsw, FilterStrategyNames) {
  EXPECT_EQ(to_string(FilterStrategy::Auto), "auto");
  EXPECT_EQ(to_string(FilterStrategy::Exact), "exact");
  EXPECT_EQ(to_string(FilterStrategy::Inline), "inline");
  EXPECT_EQ(to_string(FilterStrategy::TwoHop), "two-hop");
}

TEST(Hnsw, ReserveKeepsTheGraphAndMakesRoom) {
  const auto data = make_clustered(3000, 50, kDim, 20, 21);
  for (const bool half : {false, true}) {
    HnswParams p = params_for(Metric::L2, 1000);
    p.quantization = Quantization::SQ8;
    p.half_vectors = half;
    HnswIndex index(p);
    index.train(data.base.data.data(), 3000);
    for (std::size_t i = 0; i < 1000; ++i) index.add(i, data.base.row(i));
    std::vector<std::vector<SearchResult>> before;
    for (std::size_t q = 0; q < 50; ++q) before.push_back(index.search(data.queries.row(q), kK, {.ef = 64}));
    index.reserve(3000);
    EXPECT_EQ(index.params().max_elements, 3000u);
    for (std::size_t q = 0; q < 50; ++q) {
      const auto after = index.search(data.queries.row(q), kK, {.ef = 64});
      ASSERT_EQ(after.size(), before[q].size());
      for (std::size_t i = 0; i < after.size(); ++i) {
        EXPECT_EQ(after[i].label, before[q][i].label);  // the same graph, so the same answers
        EXPECT_EQ(after[i].distance, before[q][i].distance);
      }
    }
    index.remove(3);
    for (std::size_t i = 1000; i < 3000; ++i) index.add(i, data.base.row(i));
    EXPECT_EQ(index.live_count(), 2999u);
    EXPECT_FALSE(index.contains(3));
    EXPECT_EQ(index.search(data.base.row(2500), 1, {.ef = 64})[0].label, 2500u);
    index.reserve(10);  // never shrinks
    EXPECT_EQ(index.params().max_elements, 3000u);
  }
}

TEST(Hnsw, RequantizeRefitsCodesForVectorsOutsideTheirRanges) {
  const auto data = make_clustered(2000, 50, kDim, 20, 22);
  for (const bool half : {false, true}) {
    HnswParams p = params_for(Metric::L2, 2000);
    p.quantization = Quantization::SQ8;
    p.half_vectors = half;
    HnswIndex index(p);
    index.train(data.base.data.data(), 1000);  // the ranges of the first half only
    for (std::size_t i = 0; i < 1000; ++i) index.add(i, data.base.row(i));
    EXPECT_LT(index.code_error(), 0.001);  // rounding alone
    std::vector<float> moved(kDim);
    for (std::size_t i = 1000; i < 2000; ++i) {  // later vectors drift out of those ranges
      for (std::size_t d = 0; d < kDim; ++d) moved[d] = data.base.row(i)[d] + (d % 2 == 0 ? 4.0f : 0.0f);
      index.add(i, moved.data());
    }
    index.remove(5);
    EXPECT_GT(index.code_error(), 0.01);
    index.requantize();
    index.refine_links();
    EXPECT_LT(index.code_error(), 0.001);
    EXPECT_EQ(index.live_count(), 1999u);
    std::size_t found = 0;
    for (std::size_t i = 0; i < 2000; i += 10) {
      if (i == 5) continue;
      std::vector<float> v(kDim);
      ASSERT_TRUE(index.get_vector(i, v.data()));
      found += index.search(v.data(), 1, {.ef = 64})[0].label == i ? 1 : 0;
    }
    EXPECT_GE(found, 195u);
  }
  HnswIndex plain(params_for(Metric::L2, 10));
  EXPECT_EQ(plain.code_error(), 0.0);
  EXPECT_THROW(plain.requantize(), std::logic_error);
}

// 4-bit codes on the same graph: 16 levels on the 8-bit ranges, a walk on them that with the early-stopping
// re-rank finds what the 8-bit walk finds, the setting kept by save and load (with identical results), and
// back at 8 bits the index as it was. 200 codes are padded to 224 (whole 64-code blocks and a 32-code
// tail); 96 directions to 96.
TEST(Hnsw, FourBitCodesKeepTheGraphAndItsResults) {
  constexpr std::size_t dim = 200;
  constexpr std::size_t n = 3000;
  const auto data = make_clustered(n, 100, dim, 30, 23);
  const auto path = (std::filesystem::temp_directory_path() / "epzero_four_bit.idx").string();
  for (const Metric metric : {Metric::L2, Metric::Cosine}) {
    const auto truth = compute_ground_truth(data.base.data.data(), n, dim, data.queries.data.data(), data.queries.n, kK, metric);
    for (const std::size_t nav : {std::size_t{0}, std::size_t{96}}) {
      SCOPED_TRACE(std::string(to_string(metric)) + " nav_dim " + std::to_string(nav));
      HnswParams p;
      p.dim = dim;
      p.metric = metric;
      p.max_elements = n;
      p.M = 16;
      p.ef_construction = 100;
      p.quantization = Quantization::SQ8;
      p.nav_dim = nav;
      HnswIndex index(p);
      index.train(data.base.data.data(), n);
      for (std::size_t i = 0; i < n; ++i) index.add(i, data.base.row(i));
      const SearchOptions deep{.ef = 200, .rerank_z = 3.0f};
      const auto recall = [&](const HnswIndex& idx) {
        std::vector<std::vector<SearchResult>> results;
        for (std::size_t q = 0; q < data.queries.n; ++q) results.push_back(idx.search(data.queries.row(q), kK, deep));
        return recall_at_k(results, truth, kK);
      };
      const double error8 = index.code_error();
      const double recall8 = recall(index);

      index.set_code_bits(4);
      EXPECT_EQ(index.params().code_bits, 4u);
      const double error4 = index.code_error();
      EXPECT_GT(error4, 10.0 * error8);  // 16 levels against 256
      EXPECT_LT(error4, 0.05);
      EXPECT_GE(recall(index), recall8 - 0.02);
      std::size_t found = 0;
      for (std::size_t i = 0; i < n; i += 15) found += index.search(data.base.row(i), 1, deep)[0].label == i ? 1 : 0;
      EXPECT_GE(found, 195u);

      index.save(path);
      const auto loaded = HnswIndex::load(path);
      EXPECT_EQ(loaded->params().code_bits, 4u);
      for (std::size_t q = 0; q < data.queries.n; ++q) {
        const auto a = index.search(data.queries.row(q), kK, deep);
        const auto b = loaded->search(data.queries.row(q), kK, deep);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t r = 0; r < a.size(); ++r) EXPECT_EQ(a[r].label, b[r].label);
      }

      index.set_code_bits(8);
      EXPECT_EQ(index.params().code_bits, 8u);
      EXPECT_NEAR(index.code_error(), error8, 0.01 * error8 + 1e-9);
      EXPECT_NEAR(recall(index), recall8, 0.005);
    }
  }
  std::filesystem::remove(path);

  HnswParams bad = params_for(Metric::L2, 10);
  bad.code_bits = 5;
  EXPECT_THROW(HnswIndex{bad}, std::invalid_argument);
  bad.code_bits = 4;  // without quantization
  EXPECT_THROW(HnswIndex{bad}, std::invalid_argument);
  bad.quantization = Quantization::SQ8;
  bad.keep_vectors = false;  // nothing to re-rank with
  EXPECT_THROW(HnswIndex{bad}, std::invalid_argument);
  HnswIndex plain(params_for(Metric::L2, 10));
  EXPECT_THROW(plain.set_code_bits(4), std::logic_error);
}

TEST(Hnsw, NonFiniteVectorsAreRefused) {
  HnswIndex index(params_for(Metric::L2, 10));
  std::vector<float> v(kDim, 0.5f);
  v[4] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(index.add(1, v.data()), std::invalid_argument);
  v[4] = -std::numeric_limits<float>::infinity();
  EXPECT_THROW(index.add(1, v.data()), std::invalid_argument);
  v[4] = 0.5f;
  index.add(1, v.data());  // the label was never taken
  EXPECT_EQ(index.size(), 1u);
}

TEST(Hnsw, LoadRejectsGarbage) {
  const auto path = (std::filesystem::temp_directory_path() / "epzero_garbage.idx").string();
  {
    std::ofstream out(path, std::ios::binary);
    out << "definitely not an index";
  }
  EXPECT_THROW(HnswIndex::load(path), std::runtime_error);
  std::filesystem::remove(path);
}

TEST_F(HnswTest, ConcurrentInsertWithExactSearchAndGetVector) {
  HnswIndex index(params_for(Metric::L2));
  std::atomic<std::size_t> next{0};
  std::atomic<bool> done{false};
  std::atomic<bool> bad_vector{false};
  std::vector<std::thread> writers;
  for (int t = 0; t < 8; ++t) {
    writers.emplace_back([&] {
      for (std::size_t i = next++; i < kBase; i = next++) index.add(i, data_.base.row(i));
    });
  }
  std::thread reader([&] {
    std::vector<float> buf(kDim);
    while (!done) {
      const auto hits = index.exact_search(data_.queries.row(0), kK);
      for (const auto& h : hits) {
        if (index.get_vector(h.label, buf.data())) {
          const float* expected = data_.base.row(static_cast<std::size_t>(h.label));
          for (std::size_t d = 0; d < kDim; ++d) {
            if (buf[d] != expected[d]) bad_vector.store(true);
          }
        }
      }
    }
  });
  for (auto& w : writers) w.join();
  done = true;
  reader.join();
  EXPECT_FALSE(bad_vector.load());
  EXPECT_EQ(index.size(), kBase);
}

TEST(Hnsw, FilterExactStrategyIsExactOnQuantizedNavIndex) {
  constexpr std::size_t n = 1500, dim = 64, k = 10;
  auto data = make_clustered(n, 30, dim, 12, 42);
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = n, .M = 16, .ef_construction = 100,
               .quantization = Quantization::SQ8, .keep_vectors = true, .nav_dim = 16};
  HnswIndex index(p);
  index.train(data.base.data.data(), n);
  for (std::size_t i = 0; i < n; ++i) index.add(i, data.base.row(i));

  std::vector<std::uint64_t> allowed;
  for (std::size_t i = 0; i < n; i += 25) allowed.push_back(i);  // 60 allowed vectors
  const SearchFilter filter = index.make_filter(allowed.data(), allowed.size());

  for (std::size_t q = 0; q < data.queries.n; ++q) {
    SearchStats stats;
    const auto got = index.search(data.queries.row(q), k,
                                  {.ef = 32, .stats = &stats, .filter = &filter, .strategy = FilterStrategy::Exact});
    const auto truth = index.exact_search(data.queries.row(q), k, &filter);
    EXPECT_EQ(stats.strategy, FilterStrategy::Exact);
    ASSERT_EQ(got.size(), truth.size());
    for (std::size_t i = 0; i < truth.size(); ++i) {
      EXPECT_EQ(got[i].label, truth[i].label);
      EXPECT_NEAR(got[i].distance, truth[i].distance, 1e-5f);
    }
  }
}

TEST(Hnsw, FilteredRaBitQSearchUsesBoundedScoringAndRecalls) {
  constexpr std::size_t n = 2000, dim = 64, k = 10;
  auto data = make_clustered(n, 40, dim, 16, 77);
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = n, .M = 16, .ef_construction = 120,
               .quantization = Quantization::RaBitQ, .keep_vectors = true};
  HnswIndex index(p);
  index.train(data.base.data.data(), n);
  for (std::size_t i = 0; i < n; ++i) index.add(i, data.base.row(i));

  std::vector<std::uint64_t> allowed;
  for (std::size_t i = 0; i < n; ++i) {
    if (i % 3 == 0) allowed.push_back(i);  // ~33% selectivity (uses Inline/TwoHop graph walk)
  }
  const SearchFilter filter = index.make_filter(allowed.data(), allowed.size());
  std::size_t hits = 0, total = 0, full_evals = 0;
  for (std::size_t q = 0; q < data.queries.n; ++q) {
    SearchStats stats;
    const auto got = index.search(data.queries.row(q), k,
                                  {.ef = 96, .stats = &stats, .filter = &filter, .strategy = FilterStrategy::Inline});
    const auto truth = index.exact_search(data.queries.row(q), k, &filter);
    full_evals += stats.full_distance_computations;
    for (const auto& r : got) {
      for (const auto& t : truth) {
        if (r.label == t.label) ++hits;
      }
    }
    total += truth.size();
  }
  EXPECT_GT(full_evals, 0u);
  EXPECT_GE(static_cast<double>(hits) / static_cast<double>(total), 0.90);
}

TEST_F(HnswTest, TombstoneBeamHandlesDeletionsAndPatience) {
  HnswIndex index(params_for(Metric::L2));
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, data_.base.row(i));
  for (std::size_t i = 0; i < kBase; ++i) {
    if (i % 5 < 2) EXPECT_TRUE(index.remove(i));  // delete 40%
  }
  std::size_t hits = 0, hits_patience = 0, total = 0;
  for (std::size_t q = 0; q < 50; ++q) {
    const auto truth = index.exact_search(data_.queries.row(q), kK);
    const auto got = index.search(data_.queries.row(q), kK, {.ef = 80});
    const auto got_p = index.search(data_.queries.row(q), kK, {.ef = 80, .patience = 24});
    for (const auto& r : got) {
      EXPECT_TRUE(index.contains(r.label));
      for (const auto& t : truth) if (r.label == t.label) ++hits;
    }
    for (const auto& r : got_p) {
      EXPECT_TRUE(index.contains(r.label));
      for (const auto& t : truth) if (r.label == t.label) ++hits_patience;
    }
    total += truth.size();
  }
  EXPECT_GE(static_cast<double>(hits) / static_cast<double>(total), 0.94);
  EXPECT_GE(static_cast<double>(hits_patience) / static_cast<double>(total), 0.90);
}

TEST(Hnsw, CompactFourBitSq8BuildsAtEightBitsAndKeepsRecall) {
  constexpr std::size_t n = 1200, dim = 64, k = 10;
  auto data = make_clustered(n, 30, dim, 12, 19);
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = n, .M = 16, .ef_construction = 120,
               .quantization = Quantization::SQ8, .keep_vectors = true, .nav_dim = 32, .nav_rotate = true,
               .fast_build = true, .code_bits = 4};
  HnswIndex index(p);
  index.train(data.base.data.data(), n, 2);
  for (std::size_t i = 0; i < n; ++i) index.add(i, data.base.row(i));
  for (std::size_t i = 0; i < n; i += 4) EXPECT_TRUE(index.remove(i));

  auto compact = index.compacted(2, /*shrink_capacity=*/true);
  EXPECT_EQ(compact->params().code_bits, 4u);
  EXPECT_EQ(compact->live_count(), n - n / 4);
  EXPECT_EQ(compact->size(), n - n / 4);
  std::size_t hits = 0, total = 0;
  for (std::size_t q = 0; q < data.queries.n; ++q) {
    const auto truth = compact->exact_search(data.queries.row(q), k);
    const auto got = compact->search(data.queries.row(q), k, {.ef = 96, .rerank = 48, .rerank_z = 3.0f});
    for (const auto& r : got) {
      for (const auto& t : truth) if (r.label == t.label) ++hits;
    }
    total += truth.size();
  }
  EXPECT_GE(static_cast<double>(hits) / static_cast<double>(total), 0.92);
}

TEST(Hnsw, NavRotateLargeSubspaceIsOrthonormalAndDeterministic) {
  constexpr std::size_t n = 600, dim = 256, nav = 128;
  auto data = make_clustered(n, 0, dim, 10, 71);
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = n, .M = 16, .ef_construction = 64,
               .quantization = Quantization::SQ8, .keep_vectors = true, .nav_dim = nav, .nav_rotate = true};
  HnswIndex idx1(p), idx4(p);
  idx1.train(data.base.data.data(), n, 1);
  idx4.train(data.base.data.data(), n, 4);
  const auto& b1 = idx1.nav_basis();
  const auto& b4 = idx4.nav_basis();
  ASSERT_EQ(b1.size(), nav * dim);
  ASSERT_EQ(b4.size(), nav * dim);
  // Deterministic across thread counts (up to tiny float accumulation tolerance).
  for (std::size_t i = 0; i < b1.size(); ++i) EXPECT_NEAR(b1[i], b4[i], 1e-5f);
  // Exact orthonormality: B * B^T == I_nav.
  double max_err = 0.0;
  for (std::size_t i = 0; i < nav; ++i) {
    for (std::size_t j = i; j < nav; ++j) {
      double dot = 0.0;
      for (std::size_t d = 0; d < dim; ++d) {
        dot += static_cast<double>(b1[i * dim + d]) * static_cast<double>(b1[j * dim + d]);
      }
      const double target = (i == j) ? 1.0 : 0.0;
      max_err = std::max(max_err, std::abs(dot - target));
    }
  }
  EXPECT_LT(max_err, 1e-4);
}

TEST(Hnsw, RetrainNavAdaptsToDriftedSubspaceInPlaceAndResizes) {
  constexpr std::size_t n = 1000, dim = 128, k = 10, n_clusters = 20;
  std::mt19937_64 rng(606);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> centers_a(n_clusters * dim, 0.0f), centers_b(n_clusters * dim, 0.0f);
  for (std::size_t c = 0; c < n_clusters; ++c) {
    for (std::size_t d = 0; d < 24; ++d) centers_a[c * dim + d] = normal(rng) * 3.0f;
    for (std::size_t d = 32; d < 64; ++d) centers_b[c * dim + d] = normal(rng) * 4.0f;
  }
  std::vector<float> sub_a(n * dim, 0.0f), sub_b(n * dim, 0.0f);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = i % n_clusters;
    for (std::size_t d = 0; d < dim; ++d) {
      sub_a[i * dim + d] = centers_a[c * dim + d] + normal(rng) * (d < 24 ? 0.35f : 0.03f);
      sub_b[i * dim + d] = centers_b[c * dim + d] + normal(rng) * (d >= 32 && d < 64 ? 0.35f : 0.03f);
    }
  }
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = 2 * n, .M = 16, .ef_construction = 96,
               .quantization = Quantization::SQ8, .keep_vectors = true, .nav_dim = 32, .nav_rotate = true};
  HnswIndex idx(p);
  idx.train(sub_a.data(), n, 2);
  for (std::size_t i = 0; i < n; ++i) idx.add(i, sub_a.data() + i * dim);
  for (std::size_t i = 0; i < n; ++i) idx.add(n + i, sub_b.data() + i * dim);

  auto eval_sub_b = [&] {
    std::size_t hits = 0, total = 0;
    for (std::size_t q = 0; q < 20; ++q) {
      const float* qv = sub_b.data() + (q * 37 % n) * dim;
      const auto truth = idx.exact_search(qv, k);
      const auto got = idx.search(qv, k, {.ef = 80, .rerank = 40, .auto_shift_fallback = false});
      for (const auto& r : got) for (const auto& t : truth) if (r.label == t.label) ++hits;
      total += truth.size();
    }
    return static_cast<double>(hits) / static_cast<double>(total);
  };

  const double var_before = nav_variance(idx, 2);
  const double rec_before = eval_sub_b();
  EXPECT_LT(var_before, 0.50);
  EXPECT_LT(rec_before, 0.85);

  // In-place refit keeping nav_dim=32, then resize to nav_dim=64 (covers both sub_a and sub_b).
  idx.retrain_nav(0, 2);
  EXPECT_EQ(idx.params().nav_dim, 32u);
  EXPECT_GT(nav_variance(idx, 2), var_before + 0.25);

  idx.retrain_nav(64, 2);
  EXPECT_EQ(idx.params().nav_dim, 64u);
  EXPECT_GT(nav_variance(idx, 2), 0.90);
  EXPECT_NEAR(idx.profile().nav_variance, nav_variance(idx, 2), 0.03);
  const double rec_after = eval_sub_b();
  EXPECT_GT(rec_after, rec_before + 0.15);
  EXPECT_GE(rec_after, 0.95);
}

TEST(Hnsw, OnlineShiftFallbackRescuesOrthogonalQueries) {
  constexpr std::size_t n = 600, dim = 96, k = 10, n_clusters = 15;
  std::mt19937_64 rng(702);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> centers_a(n_clusters * dim, 0.0f), centers_b(n_clusters * dim, 0.0f);
  for (std::size_t c = 0; c < n_clusters; ++c) {
    for (std::size_t d = 0; d < 24; ++d) centers_a[c * dim + d] = normal(rng) * 3.0f;
    for (std::size_t d = 32; d < 64; ++d) centers_b[c * dim + d] = normal(rng) * 4.0f;
  }
  std::vector<float> sub_a(n * dim, 0.0f), sub_b(n * dim, 0.0f);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = i % n_clusters;
    for (std::size_t d = 0; d < dim; ++d) {
      sub_a[i * dim + d] = centers_a[c * dim + d] + normal(rng) * (d < 24 ? 0.35f : 0.03f);
      sub_b[i * dim + d] = centers_b[c * dim + d] + normal(rng) * (d >= 32 && d < 64 ? 0.35f : 0.03f);
    }
  }
  HnswParams p{.dim = dim, .metric = Metric::L2, .max_elements = 2 * n, .M = 16, .ef_construction = 96,
               .quantization = Quantization::SQ8, .keep_vectors = true, .nav_dim = 32, .nav_rotate = true};
  HnswIndex idx(p);
  idx.train(sub_a.data(), n, 2);
  for (std::size_t i = 0; i < n; ++i) idx.add(i, sub_a.data() + i * dim);
  for (std::size_t i = 0; i < n; ++i) idx.add(n + i, sub_b.data() + i * dim);

  // In-distribution sub_a queries stay on fast quantized subspace walk (no fallback).
  std::size_t id_fallbacks = 0;
  for (std::size_t q = 0; q < 10; ++q) {
    SearchStats st;
    (void)idx.search(sub_a.data() + (q * 19 % n) * dim, k, {.ef = 64, .rerank = 40, .stats = &st});
    if (st.shift_fallback) ++id_fallbacks;
  }
  EXPECT_EQ(id_fallbacks, 0u);

  // Orthogonal sub_b queries trigger automatic fallback and recover high recall with zero sample queries.
  std::size_t hits_auto = 0, hits_off = 0, total = 0, ood_fallbacks = 0;
  for (std::size_t q = 0; q < 20; ++q) {
    const float* qv = sub_b.data() + (q * 37 % n) * dim;
    const auto truth = idx.exact_search(qv, k);
    SearchStats st_auto;
    const auto got_auto = idx.search(qv, k, {.ef = 80, .rerank = 40, .stats = &st_auto});
    const auto got_off = idx.search(qv, k, {.ef = 80, .rerank = 40, .auto_shift_fallback = false});
    if (st_auto.shift_fallback) ++ood_fallbacks;
    for (const auto& r : got_auto) for (const auto& t : truth) if (r.label == t.label) ++hits_auto;
    for (const auto& r : got_off) for (const auto& t : truth) if (r.label == t.label) ++hits_off;
    total += truth.size();
  }
  EXPECT_EQ(ood_fallbacks, 20u);
  const double rec_auto = static_cast<double>(hits_auto) / static_cast<double>(total);
  const double rec_off = static_cast<double>(hits_off) / static_cast<double>(total);
  EXPECT_GE(rec_auto, 0.95);
  EXPECT_GT(rec_auto, rec_off + 0.15);
}

TEST_F(HnswTest, SearchIntoMatchesSearchExactly) {
  for (bool use_sq8 : {false, true}) {
    HnswParams p = use_sq8 ? sq8_params(Metric::L2, true) : params_for(Metric::L2);
    p.half_vectors = use_sq8;
    HnswIndex idx(p);
    if (use_sq8) idx.train(data_.base.data.data(), kBase);
    for (std::size_t i = 0; i < kBase; ++i) idx.add(i, data_.base.row(i));
    for (std::size_t i = 0; i < 400; i += 4) idx.remove(i);  // exercise TombstoneBeam 4-way path too
    std::vector<std::uint64_t> labels(kK);
    std::vector<float> dists(kK);
    for (std::size_t q = 0; q < 10; ++q) {
      for (float z : {0.0f, 3.0f}) {
        const auto expected = idx.search(data_.queries.row(q), kK, {.ef = 80, .rerank = 40, .rerank_z = z});
        const std::size_t got = idx.search_into(data_.queries.row(q), kK, labels.data(), dists.data(),
                                                {.ef = 80, .rerank = 40, .rerank_z = z});
        ASSERT_EQ(got, expected.size());
        for (std::size_t i = 0; i < got; ++i) {
          EXPECT_EQ(labels[i], expected[i].label);
          EXPECT_FLOAT_EQ(dists[i], expected[i].distance);
        }
      }
    }
  }
}

TEST(VisitedListTest, HybridHashSpillAndResetAreExact) {
  constexpr std::size_t kCap = detail::VisitedList::kHashThreshold + 500'000;
  detail::VisitedList visited(kCap);
  auto id_of = [](std::uint32_t i) {
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(i) * 499u + 13u) % kCap);
  };
  // 1) Pure L1 hash mode (< kHashMaxLoad)
  for (std::uint32_t i = 0; i < 1000; ++i) {
    const std::uint32_t id = id_of(i);
    EXPECT_FALSE(visited.test_and_set(id));
    EXPECT_TRUE(visited.test_and_set(id));
  }
  // 2) Push past kHashMaxLoad to trigger seamless spill into bitset
  const std::uint32_t total = static_cast<std::uint32_t>(detail::VisitedList::kHashMaxLoad + 500);
  for (std::uint32_t i = 1000; i < total; ++i) {
    EXPECT_FALSE(visited.test_and_set(id_of(i)));
  }
  // Every previously inserted id (both pre-spill and post-spill) must still test true!
  for (std::uint32_t i = 0; i < total; ++i) {
    EXPECT_TRUE(visited.test_and_set(id_of(i)));
  }
  // 3) Reset must clear both bitset and hash table cleanly
  visited.reset();
  for (std::uint32_t i = 0; i < 500; ++i) {
    EXPECT_FALSE(visited.test_and_set(id_of(i)));
  }
}

TEST(ParallelPoolTest, VariableThreadsNestedCallsAndExceptions) {
  for (std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
    std::vector<int> out(1000, 0);
    parallel_for(0, out.size(), threads, [&](std::size_t i) {
      // Nested parallel_for inside a worker runs inline without deadlock; outer threads==1 may parallelize inner.
      std::atomic<int> sum{0};
      parallel_for(0, 4, 2, [&](std::size_t j) { sum.fetch_add(static_cast<int>(j + 1), std::memory_order_relaxed); });
      out[i] = static_cast<int>(i) * 10 + sum.load(std::memory_order_relaxed);
    });
    for (std::size_t i = 0; i < out.size(); ++i) EXPECT_EQ(out[i], static_cast<int>(i) * 10 + 10);
  }
  EXPECT_THROW(
      parallel_for(0, 200, 4, [&](std::size_t i) {
        if (i == 77) throw std::runtime_error("boom");
      }),
      std::runtime_error);
}

TEST(HnswRepairTailTest, InDegreeStatsAndRepairTailPreserveFloorGuardAndMemory) {
  std::mt19937_64 rng(20261215ULL);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr std::size_t n = 1500, dim = 32;
  std::vector<float> base(n * dim);
  for (float& v : base) v = normal(rng);

  HnswParams p;
  p.dim = dim;
  p.metric = Metric::L2;
  p.max_elements = n;
  p.M = 8;
  p.ef_construction = 40;
  p.seed = 11;

  // Empty index check
  HnswIndex empty_idx(p);
  const InDegreeStats es = empty_idx.in_degree_stats();
  EXPECT_EQ(es.live, 0u);
  EXPECT_DOUBLE_EQ(es.tail_ratio, 1.0);
  const RepairTailResult er = empty_idx.repair_tail();
  EXPECT_EQ(er.targets_repaired, 0u);

  for (RepairScope scope : {RepairScope::RecentInDeg, RepairScope::RecentTail, RepairScope::GlobalInDeg}) {
    HnswIndex idx(p);
    for (std::size_t i = 0; i < n; ++i) idx.add(i, base.data() + i * dim);
    // Add tombstones to verify tombstoned links are ignored/reclaimed cleanly.
    for (std::size_t i = 0; i < 60; i += 3) idx.remove(i);

    auto compute_indeg_map = [&](const HnswIndex& g) {
      std::unordered_map<std::uint64_t, std::size_t> deg;
      const auto live = g.live_labels();
      for (std::uint64_t lbl : live) deg[lbl] = 0;
      for (std::uint64_t lbl : live) {
        for (std::uint64_t nbr : g.neighbors_of(lbl, 0)) {
          auto it = deg.find(nbr);
          if (it != deg.end()) ++it->second;
        }
      }
      return deg;
    };

    const InDegreeStats before_stats = idx.in_degree_stats();
    EXPECT_EQ(before_stats.live, idx.live_count());
    EXPECT_GT(before_stats.mean, 0.0);
    EXPECT_GT(before_stats.head_mean, 0.0);
    EXPECT_GT(before_stats.tail_mean, 0.0);
    EXPECT_LT(before_stats.tail_ratio, 1.0);  // incremental HNSW arrival starvation

    const std::size_t mem_before = idx.memory_bytes();
    const auto deg_before = compute_indeg_map(idx);

    RepairTailOptions opts;
    opts.budget_frac = 0.10;
    opts.scope = scope;
    opts.backlinks_per_target = 4;
    opts.ef_repair = 64;
    opts.min_safe_indeg = 4;
    opts.threads = 2;
    const RepairTailResult rep = idx.repair_tail(opts);

    EXPECT_EQ(idx.memory_bytes(), mem_before);  // strictly zero memory overhead
    EXPECT_GT(rep.targets_repaired, 0u);
    EXPECT_GT(rep.edges_added_free + rep.edges_replaced, 0u);
    EXPECT_GE(rep.tail_indeg_after, rep.tail_indeg_before);
    if (scope != RepairScope::GlobalInDeg) {
      EXPECT_GT(rep.tail_indeg_after, rep.tail_indeg_before);
    }

    // Strict in-degree floor guard invariant: no live node with in_deg <= tau loses any in-degree,
    // and no live node with in_deg > tau drops below tau.
    const auto deg_after = compute_indeg_map(idx);
    ASSERT_EQ(deg_after.size(), deg_before.size());
    for (const auto& [lbl, d0] : deg_before) {
      const std::size_t d1 = deg_after.at(lbl);
      if (d0 <= opts.min_safe_indeg) {
        EXPECT_GE(d1, d0) << "floor guard violated for protected label " << lbl;
      } else {
        EXPECT_GE(d1, opts.min_safe_indeg) << "node dropped below min_safe_indeg for label " << lbl;
      }
    }
  }
}

TEST(Hnsw, RejectsNonFiniteQueriesAndHandlesSq8Outliers) {
  constexpr std::size_t dim = 32;
  HnswParams p;
  p.dim = dim;
  p.metric = Metric::L2;
  p.max_elements = 128;
  p.M = 8;
  p.ef_construction = 40;
  p.quantization = Quantization::SQ8;
  p.nav_dim = 8;
  HnswIndex idx(p);
  std::mt19937_64 rng(99);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> base(64 * dim);
  for (float& x : base) x = norm(rng);
  idx.train(base.data(), 64);
  for (std::size_t i = 0; i < 64; ++i) idx.add(i, base.data() + i * dim);

  std::vector<float> nan_q(dim, 0.0f);
  nan_q[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW((void)idx.search(nan_q.data(), 5, {.ef = 16}), std::invalid_argument);
  EXPECT_THROW((void)idx.exact_search(nan_q.data(), 5), std::invalid_argument);
  EXPECT_THROW((void)idx.explain(nan_q.data(), 5, 0), std::invalid_argument);

  std::vector<float> inf_q(dim, 0.0f);
  inf_q[0] = std::numeric_limits<float>::infinity();
  EXPECT_THROW((void)idx.search(inf_q.data(), 5, {.ef = 16}), std::invalid_argument);

  // Huge outlier dimension exercises SQ8 Scorer and project_query outlier clamping without UB.
  std::vector<float> outlier_q(dim, 1.0f);
  outlier_q[0] = 1.0e15f;
  const auto hits = idx.search(outlier_q.data(), 5, {.ef = 32});
  ASSERT_EQ(hits.size(), 5u);
  for (const auto& h : hits) EXPECT_TRUE(std::isfinite(h.distance));
}

TEST(Hnsw, EstimatedBytesAndLoadValidateNavDimAndMetric) {
  HnswParams p;
  p.dim = 1024;
  p.max_elements = 0;
  p.quantization = Quantization::SQ8;
  p.nav_dim = 0;
  EXPECT_EQ(HnswIndex::estimated_bytes(p), 0u);
  p.nav_dim = 256;
  EXPECT_EQ(HnswIndex::estimated_bytes(p), 256u * 1024u * sizeof(float));

  // Build a small valid index, save it, then corrupt metric and nav_dim in separate copies.
  HnswParams small{.dim = 16, .metric = Metric::L2, .max_elements = 16, .M = 4, .ef_construction = 16};
  small.quantization = Quantization::SQ8;
  small.nav_dim = 4;
  HnswIndex idx(small);
  std::vector<float> data(16 * 16, 0.25f);
  for (std::size_t i = 0; i < 16; ++i) data[i * 16 + (i % 16)] = 1.0f;
  idx.train(data.data(), 16);
  for (std::size_t i = 0; i < 16; ++i) idx.add(i, data.data() + i * 16);

  const auto tmp = std::filesystem::temp_directory_path() / "epzero_corrupt_header.idx";
  idx.save(tmp.string());
  // Verify compacted() advances refined_slots_ so growth_tail() is 0.
  auto comp = idx.compacted(1, false);
  EXPECT_EQ(comp->growth_tail(0.0), 0u);

  // The stream starts with magic, version and dim. ChunkedWriter only buffers writes.
  constexpr std::streamoff metric_offset = 8 + 4 + 8;
  constexpr std::streamoff nav_offset = metric_offset + 4 + 4 * 8 + 4 + 1;
  ASSERT_EQ(HnswIndex::load(tmp.string())->size(), 16u);
  const auto check_field = [&](std::streamoff offset, auto original, auto invalid, const char* reason) {
    std::fstream file(tmp, std::ios::binary | std::ios::in | std::ios::out);
    decltype(original) value{};
    file.seekg(offset);
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    ASSERT_TRUE(file);
    ASSERT_EQ(value, original);
    file.seekp(offset);
    file.write(reinterpret_cast<const char*>(&invalid), sizeof(invalid));
    file.close();
    ASSERT_TRUE(file);
    try {
      (void)HnswIndex::load(tmp.string());
      FAIL() << "accepted " << reason;
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
    }
  };
  check_field(metric_offset, static_cast<std::uint32_t>(Metric::L2), std::uint32_t{99}, "bad metric");
  idx.save(tmp.string());
  check_field(nav_offset, std::uint64_t{4}, std::uint64_t{16}, "corrupt nav_dim");
  std::filesystem::remove(tmp);
}

}  // namespace
}  // namespace epzero
