#include "epzero/epzero_c.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#if defined(__linux__)
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* name) {
    path = fs::temp_directory_path() / (std::string("epzero_c_api_") + name + "_" + std::to_string(std::rand()));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::vector<float> make_unit_vec(std::mt19937& rng, uint32_t dim) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> v(dim);
  float norm = 0.0f;
  for (uint32_t i = 0; i < dim; ++i) {
    v[i] = dist(rng);
    norm += v[i] * v[i];
  }
  norm = std::sqrt(std::max(norm, 1e-12f));
  for (float& x : v) x /= norm;
  return v;
}

TEST(CApiTest, VersionAndMetadata) {
  EXPECT_EQ(epzero_c_api_version(), static_cast<uint32_t>(EPZERO_C_API_VERSION));
  EXPECT_STREQ(epzero_version(), "1.6.0");
  epzero_string_free(nullptr);
  epzero_index_free(nullptr);
  epzero_store_close(nullptr);
}

TEST(CApiTest, NullAndInvalidArgsSetLastError) {
  EXPECT_EQ(epzero_index_create(0, EPZERO_METRIC_L2, 100, 16, 100), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_EQ(epzero_index_create(8, 99, 100, 16, 100), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_EQ(epzero_index_create(8, EPZERO_METRIC_L2, 0, 16, 100), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_EQ(epzero_index_load(nullptr), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_EQ(epzero_index_load(""), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_NE(epzero_index_save(nullptr, "x"), EPZERO_OK);
  EXPECT_STRNE(epzero_last_error(), "");

  float dummy[4] = {1, 0, 0, 0};
  uint64_t out_l[2];
  float out_d[2];
  size_t out_n = 0;

  EXPECT_NE(epzero_index_add(nullptr, 1, dummy, 4), EPZERO_OK);
  EXPECT_NE(epzero_index_remove(nullptr, 1), EPZERO_OK);
  EXPECT_NE(epzero_index_search(nullptr, dummy, 4, 2, 32, out_l, out_d, &out_n), EPZERO_OK);
  EXPECT_EQ(epzero_index_size(nullptr), 0u);
  EXPECT_EQ(epzero_index_in_degree_stats_json(nullptr), nullptr);
  EXPECT_NE(epzero_index_repair_tail(nullptr, 10, 64, nullptr), EPZERO_OK);

  EXPECT_EQ(epzero_store_open(nullptr, 4, EPZERO_METRIC_COSINE, 64, 16, 100, EPZERO_SYNC_ALWAYS, 1), nullptr);
  EXPECT_EQ(epzero_store_open("/tmp/nonexistent", 0, EPZERO_METRIC_COSINE, 64, 16, 100, EPZERO_SYNC_ALWAYS, 1), nullptr);
  EXPECT_EQ(epzero_store_open("/tmp/nonexistent", 4, 42, 64, 16, 100, EPZERO_SYNC_ALWAYS, 1), nullptr);
  EXPECT_EQ(epzero_store_open("/tmp/nonexistent", 4, EPZERO_METRIC_COSINE, 64, 16, 100, 99, 1), nullptr);
  EXPECT_STRNE(epzero_last_error(), "");

  EXPECT_NE(epzero_store_upsert(nullptr, 1, dummy, 4, "hi", "{}"), EPZERO_OK);
  EXPECT_NE(epzero_store_remove(nullptr, 1), EPZERO_OK);
  EXPECT_NE(epzero_store_search_dense(nullptr, dummy, 4, 2, 32, out_l, out_d, &out_n), EPZERO_OK);
  EXPECT_NE(epzero_store_search_hybrid(nullptr, dummy, 4, "hi", 2, 32, 1.0, 1.0, 60.0, out_l, out_d, &out_n), EPZERO_OK);
  EXPECT_NE(epzero_store_get_vector(nullptr, 1, dummy, 4), EPZERO_OK);
  EXPECT_EQ(epzero_store_get_metadata_json(nullptr, 1), nullptr);
  EXPECT_NE(epzero_store_live_labels(nullptr, out_l, 2, &out_n), EPZERO_OK);
  EXPECT_EQ(epzero_store_count(nullptr), 0u);
  EXPECT_NE(epzero_store_flush(nullptr), EPZERO_OK);
  EXPECT_NE(epzero_store_compact(nullptr), EPZERO_OK);
  EXPECT_EQ(epzero_store_health_json(nullptr), nullptr);
}

TEST(CApiTest, StandaloneIndexLifecycleSaveLoadStatsAndRepair) {
  TempDir tmp("index");
  const uint32_t dim = 16;
  const size_t n = 200;

  epzero_index_t* idx = epzero_index_create(dim, EPZERO_METRIC_COSINE, n + 16, 12, 100);
  ASSERT_NE(idx, nullptr) << epzero_last_error();

  std::mt19937 rng(12345);
  std::vector<std::vector<float>> vecs;
  vecs.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    vecs.push_back(make_unit_vec(rng, dim));
    ASSERT_EQ(epzero_index_add(idx, 1000 + i, vecs[i].data(), dim), EPZERO_OK) << epzero_last_error();
  }
  EXPECT_EQ(epzero_index_size(idx), n);

  // Dimension mismatch fails cleanly
  EXPECT_EQ(epzero_index_add(idx, 9999, vecs[0].data(), dim - 1), EPZERO_ERR_INVALID_ARG);
  EXPECT_STRNE(epzero_last_error(), "");

  // Search finds exact self match
  uint64_t labels[5] = {};
  float dists[5] = {};
  size_t count = 0;
  ASSERT_EQ(epzero_index_search(idx, vecs[42].data(), dim, 5, 64, labels, dists, &count), EPZERO_OK);
  ASSERT_EQ(count, 5u);
  EXPECT_EQ(labels[0], 1042u);
  EXPECT_NEAR(dists[0], 0.0f, 1e-4f);

  // Remove + search no longer returns deleted label
  ASSERT_EQ(epzero_index_remove(idx, 1042), EPZERO_OK);
  EXPECT_EQ(epzero_index_size(idx), n - 1);
  ASSERT_EQ(epzero_index_search(idx, vecs[42].data(), dim, 5, 64, labels, dists, &count), EPZERO_OK);
  for (size_t i = 0; i < count; ++i) {
    EXPECT_NE(labels[i], 1042u);
  }

  // In-degree stats JSON
  char* stats_json = epzero_index_in_degree_stats_json(idx);
  ASSERT_NE(stats_json, nullptr) << epzero_last_error();
  std::string stats_str(stats_json);
  epzero_string_free(stats_json);
  EXPECT_NE(stats_str.find("\"live\":199"), std::string::npos) << stats_str;
  EXPECT_NE(stats_str.find("\"tail_ratio\":"), std::string::npos) << stats_str;

  // Tail repair
  size_t repaired = 0;
  ASSERT_EQ(epzero_index_repair_tail(idx, 20, 64, &repaired), EPZERO_OK) << epzero_last_error();
  EXPECT_GT(repaired, 0u);
  EXPECT_LE(repaired, 20u);

  // Save & Load round-trip
  const std::string save_path = (tmp.path / "idx.epzero").string();
  ASSERT_EQ(epzero_index_save(idx, save_path.c_str()), EPZERO_OK) << epzero_last_error();
  epzero_index_free(idx);

  epzero_index_t* loaded = epzero_index_load(save_path.c_str());
  ASSERT_NE(loaded, nullptr) << epzero_last_error();
  EXPECT_EQ(epzero_index_size(loaded), n - 1);

  ASSERT_EQ(epzero_index_search(loaded, vecs[7].data(), dim, 3, 64, labels, dists, &count), EPZERO_OK);
  ASSERT_EQ(count, 3u);
  EXPECT_EQ(labels[0], 1007u);
  epzero_index_free(loaded);
}

TEST(CApiTest, BatchValidationAndRecoveryGuards) {
  TempDir tmp("batch_guard");
  const auto dir = tmp.path.string();
  auto open = [&] { return epzero_store_open(dir.c_str(), 4, EPZERO_METRIC_L2, 32, 16, 100, EPZERO_SYNC_NONE, 1); };
  auto* store = open();
  ASSERT_NE(store, nullptr);
  const std::uint64_t labels[] = {7, 7};
  float vectors[] = {1, 0, 0, 0, 0, 1, 0, std::numeric_limits<float>::infinity()};
  EXPECT_EQ(epzero_store_upsert_batch(store, 2, labels, vectors, 4, nullptr, nullptr), EPZERO_ERR_INVALID_ARG);
  EXPECT_EQ(epzero_store_count(store), 0u);
  EXPECT_FALSE(fs::exists(tmp.path / "c_batch.redo"));
  vectors[7] = 0;
  ASSERT_EQ(epzero_store_upsert_batch(store, 2, labels, vectors, 4, nullptr, nullptr), EPZERO_OK);
  epzero_store_close(store);
  std::ofstream(tmp.path / "c_batch.tmp") << "unpublished";
  store = open();
  ASSERT_NE(store, nullptr);
  float out[4];
  EXPECT_EQ(epzero_store_get_vector(store, 7, out, 4), EPZERO_OK);
  EXPECT_FLOAT_EQ(out[1], 1);
  epzero_store_close(store);
  std::ofstream(tmp.path / "c_batch.redo") << "invalid batch with a bad checksum";
  EXPECT_EQ(open(), nullptr);
  EXPECT_TRUE(fs::exists(tmp.path / "c_batch.redo"));
}

#if defined(__linux__) && GTEST_HAS_DEATH_TEST
TEST(CApiBatchDeathTest, BatchCrashOnShortWrite) {
  // Limit a child process's file size to interrupt the actual WAL writes.
  // No fault switches or special code paths in the distributed library.
  for (const std::string stage : {"temporary", "vectors", "documents"}) {
    SCOPED_TRACE(stage);
    TempDir tmp("batch_crash");
    const auto dir = tmp.path.string();
    auto open = [&] { return epzero_store_open(dir.c_str(), 4, EPZERO_METRIC_L2, 32, 16, 100, EPZERO_SYNC_BATCH, 1); };
    auto* store = open();
    ASSERT_NE(store, nullptr);
    const float old[] = {1, 0, 0, 0};
    for (unsigned i = 1; i <= 16; ++i)
      ASSERT_EQ(epzero_store_upsert(store, i, old, 4, "previous search phrase", "0"), EPZERO_OK);
    ASSERT_EQ(epzero_store_flush(store), EPZERO_OK);
    epzero_store_close(store);
    const auto wal = fs::file_size(tmp.path / "wal.log");
    const auto docs = fs::file_size(tmp.path / "c_docs.wal");
    const rlim_t cap = stage == "temporary" ? 12 : stage == "vectors" ? wal + wal / 16 + 2 : docs + 5;
    const rlimit limit{cap, cap};
    const std::uint64_t labels[] = {1, 20};
    const float vectors[] = {0, 1, 0, 0, 0, 0, 1, 0};
    const char* texts[] = {"updated", "inserted"};
    const char* meta[] = {"1", "2"};
    ASSERT_EXIT({
      auto* child = open();
      if (!child || setrlimit(RLIMIT_FSIZE, &limit)) std::_Exit(80);
      std::signal(SIGXFSZ, SIG_DFL);
      epzero_store_upsert_batch(child, 2, labels, vectors, 4, texts, meta);
      std::_Exit(81);
    }, ::testing::KilledBySignal(SIGXFSZ), "");
    const bool published = stage != "temporary";
    EXPECT_EQ(fs::exists(tmp.path / "c_batch.redo"), published);
    if (stage == "documents") {
      ASSERT_EXIT({
        if (setrlimit(RLIMIT_FSIZE, &limit)) std::_Exit(82);
        std::signal(SIGXFSZ, SIG_DFL);
        open();
        std::_Exit(83);
      }, ::testing::KilledBySignal(SIGXFSZ), "");
    }
    for (int pass = 0; pass < 2; ++pass) {
      store = open();
      ASSERT_NE(store, nullptr) << epzero_last_error();
      EXPECT_FALSE(fs::exists(tmp.path / "c_batch.redo"));
      EXPECT_EQ(epzero_store_count(store), published ? 17u : 16u);
      float out[4] = {};
      EXPECT_EQ(epzero_store_get_vector(store, 1, out, 4), EPZERO_OK);
      EXPECT_FLOAT_EQ(out[published ? 1 : 0], 1);
      EXPECT_EQ(epzero_store_get_vector(store, 20, out, 4), published ? EPZERO_OK : EPZERO_ERR_NOT_FOUND);
      if (published) EXPECT_FLOAT_EQ(out[2], 1);
      char* json = epzero_store_get_metadata_json(store, 1);
      EXPECT_STREQ(json, published ? "1" : "0");
      epzero_string_free(json);
      std::uint64_t hit[2] = {};
      float scores[2] = {};
      std::size_t n = 0;
      EXPECT_EQ(epzero_store_search_hybrid(store, nullptr, 4, "inserted", 2, 32, 1, 1, 60, hit, scores, &n), EPZERO_OK);
      EXPECT_EQ(n, published ? 1u : 0u);
      if (published) EXPECT_EQ(hit[0], 20u);
      epzero_store_close(store);
    }
  }
}
#endif

TEST(CApiTest, DurableStoreHybridSearchMetadataWalRecoveryAndCompact) {
  TempDir tmp("store");
  const std::string dir = tmp.path.string();
  const uint32_t dim = 4;

  epzero_store_t* store = epzero_store_open(dir.c_str(), dim, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_ALWAYS, 1);
  ASSERT_NE(store, nullptr) << epzero_last_error();

  const float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  const float v3[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  const float v4[4] = {0.7f, 0.7f, 0.0f, 0.0f};

  ASSERT_EQ(epzero_store_upsert(store, 10, v1, dim, "reset account password authentication", "{\"title\":\"Password\"}"),
            EPZERO_OK) << epzero_last_error();
  ASSERT_EQ(epzero_store_upsert(store, 20, v2, dim, "download billing invoice pdf receipt", "{\"title\":\"Invoice\"}"),
            EPZERO_OK) << epzero_last_error();
  ASSERT_EQ(epzero_store_upsert(store, 30, v3, dim, "track parcel shipping delivery status", "{\"title\":\"Parcel\"}"),
            EPZERO_OK) << epzero_last_error();
  ASSERT_EQ(epzero_store_upsert(store, 40, v4, dim, "billing password reset helper", "{\"title\":\"Both\"}"),
            EPZERO_OK) << epzero_last_error();

  // Reject NaN vector cleanly before mutating store
  const float nan_vec[4] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f};
  EXPECT_EQ(epzero_store_upsert(store, 50, nan_vec, dim, "bad", "{}"), EPZERO_ERR_INVALID_ARG);
  EXPECT_EQ(epzero_store_count(store), 4u);

  // Dense search
  uint64_t labels[4] = {};
  float scores[4] = {};
  size_t count = 0;
  ASSERT_EQ(epzero_store_search_dense(store, v2, dim, 2, 32, labels, scores, &count), EPZERO_OK);
  ASSERT_EQ(count, 2u);
  EXPECT_EQ(labels[0], 20u);
  EXPECT_NEAR(scores[0], 0.0f, 1e-4f);

  // Hybrid search: vector close to v1, text asks for "invoice receipt" -> both dense & text contribute
  ASSERT_EQ(epzero_store_search_hybrid(store, v2, dim, "invoice pdf receipt", 3, 32, 1.0, 1.5, 60.0,
                                       labels, scores, &count),
            EPZERO_OK) << epzero_last_error();
  ASSERT_GE(count, 1u);
  EXPECT_EQ(labels[0], 20u);
  EXPECT_GT(scores[0], 0.0f);

  // Keyword-only hybrid query (NULL vector)
  ASSERT_EQ(epzero_store_search_hybrid(store, nullptr, dim, "parcel delivery", 2, 32, 1.0, 1.0, 60.0,
                                       labels, scores, &count),
            EPZERO_OK) << epzero_last_error();
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(labels[0], 30u);

  // Get vector & metadata round-trip
  float got_vec[4] = {};
  ASSERT_EQ(epzero_store_get_vector(store, 20, got_vec, dim), EPZERO_OK);
  EXPECT_NEAR(got_vec[1], 1.0f, 1e-5f);
  EXPECT_EQ(epzero_store_get_vector(store, 999, got_vec, dim), EPZERO_ERR_NOT_FOUND);

  char* meta = epzero_store_get_metadata_json(store, 20);
  ASSERT_NE(meta, nullptr);
  EXPECT_STREQ(meta, "{\"title\":\"Invoice\"}");
  epzero_string_free(meta);
  EXPECT_EQ(epzero_store_get_metadata_json(store, 999), nullptr);

  // Live labels
  uint64_t live[8] = {};
  size_t live_n = 0;
  ASSERT_EQ(epzero_store_live_labels(store, live, 8, &live_n), EPZERO_OK);
  ASSERT_EQ(live_n, 4u);
  std::sort(live, live + live_n);
  EXPECT_EQ(live[0], 10u);
  EXPECT_EQ(live[1], 20u);
  EXPECT_EQ(live[2], 30u);
  EXPECT_EQ(live[3], 40u);

  // Update metadata + remove one doc + flush
  ASSERT_EQ(epzero_store_upsert(store, 10, v1, dim, "reset password v2", "{\"title\":\"PasswordV2\"}"), EPZERO_OK);
  ASSERT_EQ(epzero_store_remove(store, 30), EPZERO_OK);
  ASSERT_EQ(epzero_store_flush(store), EPZERO_OK);
  EXPECT_EQ(epzero_store_count(store), 3u);

  // Health JSON
  char* health = epzero_store_health_json(store);
  ASSERT_NE(health, nullptr) << epzero_last_error();
  std::string health_str(health);
  epzero_string_free(health);
  EXPECT_NE(health_str.find("\"live\":3"), std::string::npos) << health_str;
  EXPECT_NE(health_str.find("\"enable_text\":true"), std::string::npos) << health_str;
  EXPECT_NE(health_str.find("\"in_degree\":"), std::string::npos) << health_str;

  // Close without compacting, then simulate torn tail bytes appended to c_docs.wal & wal.log
  epzero_store_close(store);
  {
    std::ofstream wal_docs(tmp.path / "c_docs.wal", std::ios::binary | std::ios::app);
    const char garbage[7] = {'\x7f', '\x00', '\x00', '\x00', '\xde', '\xad', '\xbe'};
    wal_docs.write(garbage, sizeof(garbage));
  }
  {
    std::ofstream wal_vec(tmp.path / "wal.log", std::ios::binary | std::ios::app);
    const char garbage[5] = {'\x10', '\x00', '\x00', '\x00', '\xaa'};
    wal_vec.write(garbage, sizeof(garbage));
  }

  // Reopen: WAL recovery must restore exact live state and truncate torn tails
  store = epzero_store_open(dir.c_str(), dim, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_BATCH, 1);
  ASSERT_NE(store, nullptr) << epzero_last_error();
  EXPECT_EQ(epzero_store_count(store), 3u);
  EXPECT_EQ(epzero_store_get_metadata_json(store, 30), nullptr);

  meta = epzero_store_get_metadata_json(store, 10);
  ASSERT_NE(meta, nullptr);
  EXPECT_STREQ(meta, "{\"title\":\"PasswordV2\"}");
  epzero_string_free(meta);

  ASSERT_EQ(epzero_store_search_hybrid(store, v1, dim, "password v2", 2, 32, 1.0, 1.0, 60.0,
                                       labels, scores, &count),
            EPZERO_OK);
  ASSERT_GE(count, 1u);
  EXPECT_EQ(labels[0], 10u);

  // Compact: snapshots c_docs.snap, truncates c_docs.wal, reclaims tombstones
  ASSERT_EQ(epzero_store_compact(store), EPZERO_OK) << epzero_last_error();
  EXPECT_TRUE(fs::exists(tmp.path / "c_docs.snap"));
  EXPECT_EQ(fs::file_size(tmp.path / "c_docs.wal"), 0u);
  epzero_store_close(store);

  // Reopen from compacted snapshots
  store = epzero_store_open(dir.c_str(), dim, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_NONE, 1);
  ASSERT_NE(store, nullptr) << epzero_last_error();
  EXPECT_EQ(epzero_store_count(store), 3u);
  meta = epzero_store_get_metadata_json(store, 40);
  ASSERT_NE(meta, nullptr);
  EXPECT_STREQ(meta, "{\"title\":\"Both\"}");
  epzero_string_free(meta);

  // Hybrid search still works after snapshot reload
  ASSERT_EQ(epzero_store_search_hybrid(store, v2, dim, "invoice receipt", 2, 32, 1.0, 1.0, 60.0,
                                       labels, scores, &count),
            EPZERO_OK);
  ASSERT_GE(count, 1u);
  EXPECT_EQ(labels[0], 20u);

  epzero_store_close(store);
}

TEST(CApiTest, ConcurrentHybridSearchUpsertBatchAndCompact) {
  TempDir tmp("concurrent_hybrid");
  const std::string dir = tmp.path.string();
  constexpr uint32_t dim = 8;

  epzero_store_t* store = epzero_store_open(dir.c_str(), dim, EPZERO_METRIC_COSINE, 256, 16, 100, EPZERO_SYNC_BATCH, 1);
  ASSERT_NE(store, nullptr) << epzero_last_error();

  // Seed initial batch including a duplicate label (last-write-wins).
  std::mt19937 rng(42);
  std::vector<uint64_t> labels = {1, 2, 3, 2};
  std::vector<float> vecs(4 * dim);
  for (size_t i = 0; i < 4; ++i) {
    auto v = make_unit_vec(rng, dim);
    std::memcpy(vecs.data() + i * dim, v.data(), dim * sizeof(float));
  }
  const char* texts[4] = {"alpha error", "beta old", "gamma info", "beta updated"};
  const char* metas[4] = {"{\"v\":1}", "{\"v\":1}", "{\"v\":1}", "{\"v\":2}"};
  ASSERT_EQ(epzero_store_upsert_batch(store, 4, labels.data(), vecs.data(), dim, texts, metas), EPZERO_OK)
      << epzero_last_error();
  EXPECT_EQ(epzero_store_count(store), 3u);
  char* meta2 = epzero_store_get_metadata_json(store, 2);
  ASSERT_NE(meta2, nullptr);
  EXPECT_STREQ(meta2, "{\"v\":2}");
  epzero_string_free(meta2);

  std::atomic<bool> stop{false};
  std::atomic<int> failures{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 3; ++t) {
    readers.emplace_back([&, t] {
      std::mt19937 lrng(100 + t);
      uint64_t out_l[5] = {};
      float out_s[5] = {};
      size_t out_n = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        auto q = make_unit_vec(lrng, dim);
        if (epzero_store_search_hybrid(store, q.data(), dim, "beta updated alpha", 5, 32, 1.0, 1.5, 60.0,
                                       out_l, out_s, &out_n) != EPZERO_OK) {
          failures.fetch_add(1);
        }
        char* hj = epzero_store_health_json(store);
        if (!hj) {
          failures.fetch_add(1);
        } else {
          epzero_string_free(hj);
        }
      }
    });
  }

  for (int round = 0; round < 12; ++round) {
    std::vector<uint64_t> bl(16);
    std::vector<float> bv(16 * dim);
    std::vector<std::string> bt(16);
    std::vector<const char*> btp(16);
    for (size_t i = 0; i < 16; ++i) {
      bl[i] = static_cast<uint64_t>(10 + (round % 4) * 16 + i);
      auto v = make_unit_vec(rng, dim);
      std::memcpy(bv.data() + i * dim, v.data(), dim * sizeof(float));
      bt[i] = "round " + std::to_string(round) + " beta token " + std::to_string(i);
      btp[i] = bt[i].c_str();
    }
    ASSERT_EQ(epzero_store_upsert_batch(store, 16, bl.data(), bv.data(), dim, btp.data(), nullptr), EPZERO_OK)
        << epzero_last_error();
    if (round % 3 == 2) {
      ASSERT_EQ(epzero_store_compact(store), EPZERO_OK) << epzero_last_error();
    }
  }

  stop.store(true, std::memory_order_relaxed);
  for (auto& th : readers) th.join();
  EXPECT_EQ(failures.load(), 0);
  epzero_store_close(store);
}

#if defined(__linux__)
TEST(CApiTest, CrossProcessStoreLockRejectsSecondWriter) {
  TempDir tmp("cross_proc_lock");
  const std::string dir = tmp.path.string();
  epzero_store_t* store = epzero_store_open(dir.c_str(), 4, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_BATCH, 0);
  ASSERT_NE(store, nullptr) << epzero_last_error();

  pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    epzero_store_t* second = epzero_store_open(dir.c_str(), 4, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_BATCH, 0);
    if (second != nullptr) {
      epzero_store_close(second);
      ::_exit(1);
    }
    ::_exit(0);
  }
  int status = 0;
  ASSERT_EQ(::waitpid(pid, &status, 0), pid);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);

  epzero_store_close(store);

  // After closing, a second process must be able to open cleanly.
  pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    epzero_store_t* second = epzero_store_open(dir.c_str(), 4, EPZERO_METRIC_COSINE, 32, 16, 100, EPZERO_SYNC_BATCH, 0);
    if (!second) ::_exit(1);
    epzero_store_close(second);
    ::_exit(0);
  }
  status = 0;
  ASSERT_EQ(::waitpid(pid, &status, 0), pid);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif

}  // namespace
