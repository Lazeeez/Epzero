#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <limits>
#include <fstream>
#include <random>
#include <set>
#include <thread>

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)  // fork() and kill -9
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "epzero/database.h"
#include "epzero/dataset.h"

namespace epzero {
namespace {

namespace fs = std::filesystem;
constexpr std::size_t kDim = 16;

class DatabaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() / ("epzero_db_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
                                        "_" + ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(dir_);
    data_ = make_clustered(2000, 50, kDim, 20, 5);
  }
  void TearDown() override { fs::remove_all(dir_); }

  HnswParams params(std::size_t max_elements = 3000) const {
    return {.dim = kDim, .metric = Metric::L2, .max_elements = max_elements, .M = 12, .ef_construction = 64};
  }
  std::unique_ptr<Database> open(DatabaseOptions options = {}) { return Database::open(dir_.string(), params(), options); }
  const float* row(std::size_t i) const { return data_.base.row(i); }
  fs::path wal() const { return dir_ / "wal.log"; }

  fs::path dir_;
  SyntheticData data_;
};

// Same labels, and each label's nearest neighbor is itself (so its vector survived intact).
// `replaced` counts live labels left out of `live` because their vector changed.
void expect_contents(const Database& db, const SyntheticData& data, const std::set<std::size_t>& live,
                     std::size_t replaced = 0) {
  EXPECT_EQ(db.size(), live.size() + replaced);
  for (std::size_t i : live) {
    EXPECT_TRUE(db.index().contains(i)) << i;
    const auto hits = db.search(data.base.row(i), 1, {.ef = 64});
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(hits[0].label, i);
    EXPECT_FLOAT_EQ(hits[0].distance, 0.0f);
  }
}

TEST_F(DatabaseTest, RejectedWritesAreNeverLogged) {
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/10));
    for (std::size_t i = 0; i < 10; ++i) db->upsert(i, row(i));
    EXPECT_THROW(db->upsert(10, row(10)), std::length_error);  // full: nothing to reclaim
    db->upsert(3, row(3));                                       // a replace still fits
    const std::uint64_t again[] = {5, 6};
    std::vector<float> pair(row(5), row(5) + 2 * kDim);
    db->upsert_batch(again, pair.data(), 2);                     // so does a batch of replaces
    const std::uint64_t twice[] = {4, 4};
    std::vector<float> two(row(4), row(4) + 2 * kDim);
    EXPECT_THROW(db->upsert_batch(twice, two.data(), 2), std::invalid_argument);
  }
  // Had a rejected write reached the log, replaying it would fail on every open.
  auto db = Database::open(dir_.string(), params(10));
  EXPECT_EQ(db->size(), 10u);
  EXPECT_FALSE(db->index().contains(10));
  EXPECT_EQ(db->last_lsn(), 13u);
}

// A vector holding a NaN or an infinity is refused before it reaches the log. One that an older version logged
// (as a replica receives it from an older primary) is logged, skipped and counted, here and on every recovery.
TEST_F(DatabaseTest, NonFiniteVectorsAreRefusedOrSkipped) {
  std::vector<float> bad(row(7), row(7) + kDim);
  bad[3] = std::numeric_limits<float>::quiet_NaN();
  {
    auto db = open();
    db->upsert(1, row(1));
    EXPECT_THROW(db->upsert(2, bad.data()), std::invalid_argument);
    const std::uint64_t pair[] = {3, 4};
    std::vector<float> two(row(3), row(3) + 2 * kDim);
    two[kDim + 5] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(db->upsert_batch(pair, two.data(), 2), std::invalid_argument);
    EXPECT_EQ(db->last_lsn(), 1u);
  }
  auto replica = Database::open((dir_ / "replica").string(), params());
  LogRecord good{LogRecord::Type::Upsert, 1, 1, std::vector<float>(row(1), row(1) + kDim)};
  LogRecord old{LogRecord::Type::Upsert, 2, 2, bad};
  replica->apply({good, old});
  EXPECT_EQ(replica->last_lsn(), 2u);
  EXPECT_EQ(replica->size(), 1u);
  EXPECT_EQ(replica->recovery().skipped, 1u);
  replica.reset();
  replica = Database::open((dir_ / "replica").string(), params());
  EXPECT_EQ(replica->last_lsn(), 2u);
  EXPECT_EQ(replica->recovery().replayed, 1u);
  EXPECT_EQ(replica->recovery().skipped, 1u);
  auto db = open();  // the primary opens: its refused writes were never logged
  EXPECT_EQ(db->size(), 1u);
}

TEST_F(DatabaseTest, UntrainedQuantizedWritesAreRejected) {
  HnswParams p = params();
  p.quantization = Quantization::SQ8;
  {
    auto db = Database::open(dir_.string(), p);
    EXPECT_THROW(db->upsert(1, row(1)), std::logic_error);
  }
  auto db = Database::open(dir_.string(), p);  // opens: the rejected write was never logged
  EXPECT_EQ(db->last_lsn(), 0u);
}

TEST_F(DatabaseTest, RecoversWritesFromTheLog) {
  std::set<std::size_t> live;
  {
    auto db = open();
    for (std::size_t i = 0; i < 500; ++i) {
      db->upsert(i, row(i));
      live.insert(i);
    }
    for (std::size_t i = 0; i < 500; i += 7) {
      EXPECT_TRUE(db->remove(i));
      live.erase(i);
    }
    EXPECT_FALSE(db->remove(0));        // already gone: nothing logged
    db->upsert(3, row(1000));           // replace a vector
    live.erase(3);                      // still live, but no longer its own nearest neighbor
  }  // no checkpoint, no clean shutdown step: everything must come back from wal.log
  auto db = open();
  EXPECT_FALSE(db->recovery().loaded_snapshot);
  EXPECT_EQ(db->recovery().replayed, 500 + 72 + 1);
  EXPECT_EQ(db->recovery().truncated_bytes, 0u);
  expect_contents(*db, data_, live, /*replaced=*/1);
  EXPECT_EQ(db->search(row(1000), 1, {.ef = 64})[0].label, 3u);  // replaced vector
  EXPECT_EQ(db->last_lsn(), 500u + 72 + 1);
}

TEST_F(DatabaseTest, TornFinalRecordIsTruncatedAtEveryLength) {
  {
    auto db = open();
    for (std::size_t i = 0; i < 20; ++i) db->upsert(i, row(i));
  }
  const auto full = fs::file_size(wal());
  const std::size_t record = 8 + 17 + kDim * sizeof(float);
  std::vector<char> original(full);
  std::ifstream(wal(), std::ios::binary).read(original.data(), static_cast<std::streamsize>(full));

  // Cut the last record at every possible byte: recovery keeps the first 19 and drops the rest.
  for (std::size_t cut = 1; cut < record; ++cut) {
    std::ofstream(wal(), std::ios::binary | std::ios::trunc).write(original.data(), static_cast<std::streamsize>(full - cut));
    auto db = open();
    EXPECT_EQ(db->recovery().replayed, 19u) << "cut " << cut;
    EXPECT_EQ(db->recovery().truncated_bytes, record - cut);
    EXPECT_FALSE(db->index().contains(19));
    EXPECT_EQ(fs::file_size(wal()), full - record);
    db->upsert(19, row(19));  // appends cleanly after the truncation point
  }
  auto db = open();
  EXPECT_EQ(db->recovery().replayed, 20u);
  EXPECT_TRUE(db->index().contains(19));
}

TEST_F(DatabaseTest, CorruptRecordStopsReplay) {
  {
    auto db = open();
    for (std::size_t i = 0; i < 10; ++i) db->upsert(i, row(i));
  }
  const std::size_t record = 8 + 17 + kDim * sizeof(float);
  {
    std::fstream f(wal(), std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(static_cast<std::streamoff>(record * 6 + 30));  // flip a byte inside record #7's vector
    char byte;
    f.read(&byte, 1);
    byte ^= 0x5a;
    f.seekp(static_cast<std::streamoff>(record * 6 + 30));
    f.write(&byte, 1);
  }
  auto db = open();
  EXPECT_EQ(db->recovery().replayed, 6u);  // everything before the checksum mismatch
  EXPECT_EQ(db->recovery().truncated_bytes, record * 4);
  EXPECT_TRUE(db->index().contains(5));
  EXPECT_FALSE(db->index().contains(6));
}

TEST_F(DatabaseTest, CheckpointThenMoreWritesThenCrash) {
  std::set<std::size_t> live;
  {
    auto db = open();
    for (std::size_t i = 0; i < 300; ++i) {
      db->upsert(i, row(i));
      live.insert(i);
    }
    db->checkpoint();
    EXPECT_EQ(fs::file_size(wal()), 0u);
    for (std::size_t i = 300; i < 400; ++i) {
      db->upsert(i, row(i));
      live.insert(i);
    }
    db->remove(10);
    live.erase(10);
  }
  // A crashed checkpoint may leave a temporary snapshot behind; it must be ignored.
  std::ofstream(dir_ / "snapshot.tmp") << "half-written";
  auto db = open();
  EXPECT_TRUE(db->recovery().loaded_snapshot);
  EXPECT_EQ(db->recovery().snapshot_lsn, 300u);
  EXPECT_EQ(db->recovery().replayed, 101u);
  expect_contents(*db, data_, live);
}

TEST_F(DatabaseTest, AutomaticCheckpointAndCompaction) {
  DatabaseOptions options;
  options.checkpoint_bytes = 20'000;  // a checkpoint every ~240 records
  options.compact_ratio = 0.2;
  std::set<std::size_t> live;
  {
    auto db = open(options);
    for (std::size_t round = 0; round < 3; ++round) {
      for (std::size_t i = 0; i < 400; ++i) {
        db->upsert(i, row(i + round * 400));  // rewrite the same labels: tombstones pile up
        live.insert(i);
      }
    }
    EXPECT_LT(db->index().deleted_count(), 400u);  // compaction reclaimed most tombstones
  }
  auto db = open(options);
  EXPECT_TRUE(db->recovery().loaded_snapshot);
  EXPECT_EQ(db->size(), 400u);
  for (std::size_t i = 0; i < 400; i += 37) EXPECT_EQ(db->search(row(i + 800), 1, {.ef = 64})[0].label, i);
}

TEST_F(DatabaseTest, BatchUpsertAndSq8Persist) {
  HnswParams p = params();
  p.quantization = Quantization::SQ8;
  std::vector<std::uint64_t> labels(1000);
  for (std::size_t i = 0; i < labels.size(); ++i) labels[i] = i;
  {
    DatabaseOptions options;
    options.sync = SyncMode::Batch;
    auto db = Database::open(dir_.string(), p, options);
    db->train(data_.base.data.data(), 2000);  // checkpoints the trained ranges
    db->upsert_batch(labels.data(), data_.base.data.data(), labels.size(), 4);
  }
  auto db = Database::open(dir_.string(), params(), {});  // params ignored: the snapshot wins
  EXPECT_EQ(db->index().params().quantization, Quantization::SQ8);
  EXPECT_EQ(db->recovery().replayed, 1000u);
  for (std::size_t i = 0; i < 1000; i += 50) EXPECT_EQ(db->search(row(i), 1, {.ef = 64})[0].label, i);
}

// ---------- Replication primitives ----------

TEST_F(DatabaseTest, ReplicaMirrorsPrimaryLog) {
  auto primary = Database::open((dir_ / "primary").string(), params());
  auto replica = Database::open((dir_ / "replica").string(), params());
  for (std::size_t i = 0; i < 200; ++i) replica->apply({primary->upsert(i, row(i))});
  replica->apply({*primary->remove(7)});
  std::vector<std::uint64_t> labels = {500, 501, 502};
  replica->apply(primary->upsert_batch(labels.data(), row(500), labels.size()));

  EXPECT_EQ(replica->last_lsn(), primary->last_lsn());
  EXPECT_EQ(replica->size(), primary->size());
  for (std::size_t q = 0; q < 20; ++q) {
    const auto a = primary->search(data_.queries.row(q), 5, {.ef = 64});
    const auto b = replica->search(data_.queries.row(q), 5, {.ef = 64});
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].label, b[i].label);
  }
  // The replica's own log recovers it just like a primary's.
  replica.reset();
  replica = Database::open((dir_ / "replica").string(), params());
  EXPECT_EQ(replica->last_lsn(), primary->last_lsn());
}

TEST_F(DatabaseTest, ReplicaRejectsGapsAndCatchesUp) {
  auto primary = Database::open((dir_ / "primary").string(), params());
  auto replica = Database::open((dir_ / "replica").string(), params());
  replica->apply({primary->upsert(0, row(0))});
  primary->upsert(1, row(1));                 // the replica misses this one
  const auto third = primary->upsert(2, row(2));
  EXPECT_THROW(replica->apply({third}), std::runtime_error);

  // Catch up from the primary's log.
  const auto missing = primary->records_since(replica->last_lsn());
  ASSERT_TRUE(missing.has_value());
  EXPECT_EQ(missing->size(), 2u);
  replica->apply(*missing);
  EXPECT_EQ(replica->last_lsn(), 3u);
  EXPECT_TRUE(replica->index().contains(1));
}

TEST_F(DatabaseTest, SnapshotBootstrapsAReplicaPastACheckpoint) {
  auto primary = Database::open((dir_ / "primary").string(), params());
  for (std::size_t i = 0; i < 300; ++i) primary->upsert(i, row(i));
  primary->checkpoint();
  primary->upsert(300, row(300));
  EXPECT_FALSE(primary->records_since(10).has_value());  // folded into the snapshot
  EXPECT_EQ(primary->records_since(300)->size(), 1u);

  auto replica = Database::open((dir_ / "replica").string(), params());
  replica->upsert(9999, row(1999));  // stale state that must be discarded
  const auto [lsn, bytes] = primary->export_snapshot();
  replica->import_snapshot(lsn, bytes);
  EXPECT_EQ(replica->last_lsn(), 301u);
  EXPECT_FALSE(replica->index().contains(9999));
  replica->apply({primary->upsert(301, row(301))});  // and then follows the live stream

  replica.reset();  // the imported snapshot is this node's durable checkpoint now
  replica = Database::open((dir_ / "replica").string(), params());
  EXPECT_EQ(replica->size(), 302u);
  EXPECT_EQ(replica->last_lsn(), 302u);
}

TEST(Crc32c, KnownVector) {
  // RFC 3720 test vector: CRC-32C of "123456789".
  EXPECT_EQ(crc32c("123456789", 9), 0xE3069283u);
}

TEST_F(DatabaseTest, ReplicaApplyFailureDoesNotPoisonWal) {
  HnswParams small = params();
  small.max_elements = 4;
  auto primary = Database::open((dir_ / "primary").string(), params());
  auto replica = Database::open((dir_ / "replica").string(), small);

  std::vector<LogRecord> batch;
  for (std::size_t i = 0; i < 6; ++i) batch.push_back(primary->upsert(i, row(i)));
  EXPECT_THROW(replica->apply(batch), std::length_error);
  EXPECT_EQ(replica->size(), 0u);
  EXPECT_EQ(replica->last_lsn(), 0u);

  // Reopening the replica must not fail on poisoned WAL records.
  replica.reset();
  replica = Database::open((dir_ / "replica").string(), small);
  EXPECT_EQ(replica->size(), 0u);
  EXPECT_EQ(replica->last_lsn(), 0u);
}

TEST_F(DatabaseTest, AutoGrowDoublesCapacityAndRecovers) {
  DatabaseOptions opts;
  opts.auto_grow = true;
  opts.checkpoint_bytes = 0;  // keep records in WAL to test recovery growth too
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/8), opts);
    for (std::size_t i = 0; i < 15; ++i) db->upsert(i, row(i));
    std::vector<std::uint64_t> batch_ids;
    std::vector<float> batch_vecs;
    for (std::size_t i = 15; i < 35; ++i) {
      batch_ids.push_back(i);
      batch_vecs.insert(batch_vecs.end(), row(i), row(i) + kDim);
    }
    db->upsert_batch(batch_ids.data(), batch_vecs.data(), batch_ids.size(), 2);
    EXPECT_EQ(db->size(), 35u);
    EXPECT_GE(db->index().params().max_elements, 35u);
  }
  auto reopened = Database::open(dir_.string(), params(/*max_elements=*/8), opts);
  EXPECT_EQ(reopened->size(), 35u);
  std::set<std::size_t> live;
  for (std::size_t i = 0; i < 35; ++i) live.insert(i);
  expect_contents(*reopened, data_, live);
}

TEST_F(DatabaseTest, RetrainNavCheckpointsDurably) {
  HnswParams p = params(500);
  p.dim = 64;
  p.quantization = Quantization::SQ8;
  p.nav_dim = 16;
  p.keep_vectors = true;
  auto wide = make_clustered(300, 10, 64, 8, 29);
  DatabaseOptions opts;
  opts.auto_grow = true;
  {
    auto db = Database::open(dir_.string(), p, opts);
    db->train(wide.base.data.data(), 200, 2);
    std::vector<std::uint64_t> ids(200);
    for (std::size_t i = 0; i < 200; ++i) ids[i] = i;
    db->upsert_batch(ids.data(), wide.base.data.data(), 200, 2);
    db->retrain_nav(32, 2);
    EXPECT_EQ(db->index().params().nav_dim, 32u);
  }
  auto reopened = Database::open(dir_.string(), p, opts);
  EXPECT_EQ(reopened->index().params().nav_dim, 32u);
  EXPECT_EQ(reopened->size(), 200u);
}

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)  // fork() and kill -9
// A real crash: a child process writes with fsync-per-write and reports each acknowledged label
// through a pipe; the parent SIGKILLs it at a random moment. Every acknowledged write must be
// there after recovery, and the database must still open cleanly.
TEST_F(DatabaseTest, SurvivesKillNineMidWrite) {
  for (int trial = 0; trial < 3; ++trial) {
    fs::remove_all(dir_);
    int fds[2];
    ASSERT_EQ(pipe(fds), 0);
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      close(fds[0]);
      DatabaseOptions options;
      options.checkpoint_bytes = 30'000;  // also crash in and around checkpoints
      auto db = Database::open(dir_.string(), params(), options);
      for (std::uint64_t i = 0;; i = (i + 1) % 2000) {
        db->upsert(i, data_.base.row(i));
        if (write(fds[1], &i, sizeof(i)) != sizeof(i)) _exit(1);
      }
    }
    close(fds[1]);
    std::mt19937 rng(static_cast<unsigned>(trial) + 1);
    std::set<std::uint64_t> acknowledged;
    std::uint64_t label;
    const std::size_t stop_after = 200 + rng() % 800;
    while (acknowledged.size() < stop_after && read(fds[0], &label, sizeof(label)) == sizeof(label)) {
      acknowledged.insert(label);
    }
    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
    close(fds[0]);

    auto db = open();
    for (std::uint64_t l : acknowledged) EXPECT_TRUE(db->index().contains(l)) << "lost acknowledged write " << l;
  }
}
#endif

TEST_F(DatabaseTest, FilteredSearchBatchIntoAndOnlineCompact) {
  DatabaseOptions opts;
  opts.auto_grow = true;
  auto db = Database::open(dir_.string(), params(/*max_elements=*/64), opts);
  for (std::size_t i = 0; i < 200; ++i) db->upsert(i, row(i));
  for (std::size_t i = 0; i < 60; ++i) db->remove(i);

  std::vector<std::uint64_t> allowed;
  for (std::size_t i = 60; i < 200; i += 2) allowed.push_back(i);
  const auto filt = db->search_filtered(data_.queries.row(0), 5, allowed.data(), allowed.size(), {.ef = 80});
  ASSERT_EQ(filt.size(), 5u);
  for (const auto& r : filt) EXPECT_EQ(r.label % 2, 0u);

  std::vector<std::int64_t> batch_lbl(10 * 5);
  std::vector<float> batch_dist(10 * 5);
  db->search_batch_into(data_.queries.data.data(), 10, 5, batch_lbl.data(), batch_dist.data(), {.ef = 80},
                        allowed.data(), allowed.size(), 4);
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(static_cast<std::uint64_t>(batch_lbl[i]), filt[i].label);
    EXPECT_FLOAT_EQ(batch_dist[i], filt[i].distance);
  }

  EXPECT_EQ(db->deleted_count(), 60u);
  EXPECT_TRUE(db->contains(100));
  EXPECT_FALSE(db->contains(10));
  std::vector<float> vec(kDim);
  EXPECT_TRUE(db->get_vector(100, vec.data()));
  EXPECT_EQ(db->compact(2, /*shrink_capacity=*/true), 60u);
  EXPECT_EQ(db->deleted_count(), 0u);
  EXPECT_EQ(db->size(), 140u);
}

TEST_F(DatabaseTest, HealthRefineLinksAndExtraBacklinks) {
  DatabaseOptions opts;
  opts.auto_grow = true;
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/64), opts);
    db->set_extra_backlinks(4);
    for (std::size_t i = 0; i < 150; ++i) db->upsert(i, row(i));
    for (std::size_t i = 0; i < 20; ++i) db->remove(i);
    const auto h = db->health(2);
    EXPECT_EQ(h.live, 130u);
    EXPECT_EQ(h.deleted, 20u);
    const std::size_t refined = db->refine_links(/*threads=*/2, /*ef=*/64, /*first=*/100, /*around=*/true);
    EXPECT_GT(refined, 0u);
  }
  auto reopened = Database::open(dir_.string(), params(/*max_elements=*/64), opts);
  EXPECT_EQ(reopened->size(), 130u);
  const auto res = reopened->search(row(140), 5, {.ef = 64});
  ASSERT_FALSE(res.empty());
  EXPECT_EQ(res[0].label, 140u);
}

TEST_F(DatabaseTest, ConcurrentGroupCommitCoalescesFsyncsAndIsolatesErrors) {
  DatabaseOptions opts;
  opts.sync = SyncMode::Always;
  opts.auto_grow = true;
  opts.group_commit = true;
  opts.group_commit_max_batch = 32;
#ifdef __EMSCRIPTEN__
  // Emscripten NODERAWFS proxies write()/fsync() from worker pthreads synchronously to the main
  // thread, which deadlocks while main() is blocked in std::thread::join() without PROXY_TO_PTHREAD.
  // Exercise the group-commit path and NaN error isolation on the main thread in WASM.
  constexpr std::size_t kTotalValid = 40;
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/16), opts);
    for (std::size_t i = 0; i < kTotalValid; ++i) {
      const LogRecord rec = db->upsert(i, row(i));
      EXPECT_EQ(rec.label, i);
      EXPECT_GT(rec.lsn, 0u);
    }
    std::vector<float> bad(kDim, std::numeric_limits<float>::quiet_NaN());
    EXPECT_THROW((void)db->upsert(999'000, bad.data()), std::invalid_argument);
    EXPECT_EQ(db->size(), kTotalValid);
    EXPECT_EQ(db->last_lsn(), kTotalValid);
    EXPECT_EQ(db->fsync_count(), kTotalValid);
  }
  auto reopened = Database::open(dir_.string(), params(/*max_elements=*/16), opts);
  EXPECT_EQ(reopened->size(), kTotalValid);
  EXPECT_EQ(reopened->recovery().replayed, kTotalValid);
  EXPECT_EQ(reopened->recovery().truncated_bytes, 0u);
#else
  constexpr std::size_t kThreads = 8;
  constexpr std::size_t kPerThread = 20;
  constexpr std::size_t kTotalValid = kThreads * kPerThread;

  std::uint64_t fsyncs = 0;
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/64), opts);
    std::vector<std::thread> workers;
    std::atomic<std::size_t> bad_caught{0};
    for (std::size_t t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t] {
        for (std::size_t j = 0; j < kPerThread; ++j) {
          const std::uint64_t id = static_cast<std::uint64_t>(t * kPerThread + j);
          const LogRecord rec = db->upsert(id, row(id));
          EXPECT_EQ(rec.label, id);
          EXPECT_GT(rec.lsn, 0u);
        }
        // Inject one invalid NaN write per thread; must fail only for the caller and never poison WAL.
        std::vector<float> bad(kDim, std::numeric_limits<float>::quiet_NaN());
        try {
          (void)db->upsert(999'000 + t, bad.data());
        } catch (const std::invalid_argument&) {
          bad_caught.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (auto& w : workers) w.join();
    EXPECT_EQ(bad_caught.load(), kThreads);
    EXPECT_EQ(db->size(), kTotalValid);
    EXPECT_EQ(db->last_lsn(), kTotalValid);
    fsyncs = db->fsync_count();
    EXPECT_GT(fsyncs, 0u);
    EXPECT_LT(fsyncs, kTotalValid);  // concurrent writers coalesced into fewer fsyncs
  }
  auto reopened = Database::open(dir_.string(), params(/*max_elements=*/64), opts);
  EXPECT_EQ(reopened->size(), kTotalValid);
  EXPECT_EQ(reopened->recovery().replayed, kTotalValid);
  EXPECT_EQ(reopened->recovery().truncated_bytes, 0u);
#endif
}

TEST_F(DatabaseTest, ImportSnapshotValidatesBeforeReplacingLiveSnapshot) {
  {
    auto db = Database::open(dir_.string(), params(/*max_elements=*/32));
    db->upsert(1, row(1));
    db->upsert(2, row(2));
    db->checkpoint();
    const std::uint64_t live_lsn = db->last_lsn();
    EXPECT_THROW(db->import_snapshot(live_lsn, "not a valid epzero snapshot"), std::runtime_error);
    EXPECT_EQ(db->size(), 2u);
    EXPECT_TRUE(db->contains(1));
    EXPECT_TRUE(db->contains(2));
  }
  auto reopened = Database::open(dir_.string(), params(/*max_elements=*/32));
  EXPECT_EQ(reopened->size(), 2u);
  EXPECT_TRUE(reopened->contains(1));
  EXPECT_TRUE(reopened->contains(2));
}

TEST_F(DatabaseTest, RequantizeAndLockedAccessorsPersistDurably) {
  HnswParams p = params(/*max_elements=*/128);
  p.quantization = Quantization::SQ8;
  {
    auto db = Database::open(dir_.string(), p);
    EXPECT_EQ(db->dim(), kDim);
    EXPECT_EQ(db->capacity(), 128u);
    EXPECT_FALSE(db->trained());
    std::vector<float> init(40 * kDim);
    for (std::size_t i = 0; i < 40; ++i) std::memcpy(init.data() + i * kDim, row(i), kDim * sizeof(float));
    db->train(init.data(), 40);
    EXPECT_TRUE(db->trained());
    for (std::size_t i = 0; i < 40; ++i) db->upsert(i, row(i));
    std::vector<float> drifted(kDim);
    for (std::size_t i = 40; i < 80; ++i) {
      for (std::size_t d = 0; d < kDim; ++d) drifted[d] = row(i)[d] + 8.0f;
      db->upsert(i, drifted.data());
    }
    EXPECT_EQ(db->slot_count(), 80u);
    const auto [before, after] = db->requantize(/*refine=*/true, /*threads=*/2);
    EXPECT_GT(before, after);
    EXPECT_LT(after, 0.01);
  }
  auto reopened = Database::open(dir_.string(), p);
  EXPECT_EQ(reopened->size(), 80u);
  EXPECT_LT(reopened->health().code_error, 0.01);
}

}  // namespace
}  // namespace epzero
