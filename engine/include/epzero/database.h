#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

#include "epzero/auto.h"
#include "epzero/hnsw.h"

namespace epzero {

enum class SyncMode {
  Always,  // fsync after every write: an acknowledged write survives power loss
  Batch,   // group commit: fsync on flush() (and at checkpoints); fastest durable bulk loading
  None,    // leave it to the OS: survives a process crash, not a power loss
};

struct DatabaseOptions {
  SyncMode sync = SyncMode::Always;
  // Checkpoint automatically once the write-ahead log grows past this many bytes (0 = never).
  std::size_t checkpoint_bytes = std::size_t{256} << 20;
  // Rebuild without tombstones at a checkpoint once this fraction of slots is deleted.
  double compact_ratio = 0.25;
  // Grow capacity automatically (doubling via reserve()) instead of throwing length_error when full.
  bool auto_grow = false;
  // Leader/follower WAL group commit under SyncMode::Always: concurrent upsert()/remove() callers
  // share a single contiguous write + fsync without spawning background threads.
  bool group_commit = true;
  std::size_t group_commit_max_batch = 64;
};

// One logged write. Replication ships these verbatim, so a replica's log is the primary's log.
struct LogRecord {
  enum class Type : std::uint8_t { Upsert = 1, Remove = 2 };
  Type type = Type::Upsert;
  std::uint64_t lsn = 0;
  std::uint64_t label = 0;
  std::vector<float> vector;  // empty for Remove
};

struct RecoveryInfo {
  bool loaded_snapshot = false;
  std::uint64_t snapshot_lsn = 0;
  std::size_t replayed = 0;           // WAL records applied on top of the snapshot
  std::size_t truncated_bytes = 0;    // torn or corrupt tail removed from the WAL
  std::size_t skipped = 0;            // logged vectors with a NaN or infinity (older versions accepted them), not applied
};

// A durable vector collection: an HnswIndex plus a write-ahead log in a directory.
//
//   dir/snapshot-<lsn>.epzero  index snapshot containing every write up to log sequence number lsn
//   dir/CHECKPOINT           which lsn (and so which snapshot) is current, checksummed
//   dir/wal.log              records: [u32 length][u32 crc32c][u8 type][u64 lsn][u64 label][vector]
//
// Every write is appended to the log (and, with SyncMode::Always, fsynced) before it is applied,
// so a crash at any point loses nothing that was acknowledged. Recovery loads the current
// snapshot, replays records with a newer lsn, and truncates the log at the first incomplete or
// corrupt record (a torn final write). A checkpoint writes and fsyncs a new snapshot, then
// atomically renames a new CHECKPOINT over the old one, and only then truncates the log, so a
// crash at any step leaves a consistent snapshot + log pair.
//
// Thread safety: writes are serialized (log order is apply order); search() runs concurrently
// with writes and with other searches.
class Database {
 public:
  // Opens `dir`, creating it with `params` if it holds no database.
  static std::unique_ptr<Database> open(const std::string& dir, const HnswParams& params,
                                        const DatabaseOptions& options = {});
  ~Database();

  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;

  // SQ8 collections must be trained before the first write (the ranges are part of the snapshot
  // and are persisted by an immediate checkpoint).
  void train(const float* data, std::size_t n, std::size_t threads = 0);
  // SQ8 with full vectors: refits the principal-direction basis and code ranges in place on live
  // vectors (zero graph rebuild) and checkpoints the updated snapshot immediately.
  void retrain_nav(std::size_t new_nav_dim = 0, std::size_t threads = 0);
  // SQ8 with full vectors: refits 8-bit code ranges on live vectors (optionally reconnecting links),
  // then checkpoints durably. Returns {code_error_before, code_error_after}.
  std::pair<double, double> requantize(bool refine = false, std::size_t threads = 0);

  // Inserts or replaces the vector for `label`; returns the logged record (for replication).
  LogRecord upsert(std::uint64_t label, const float* vector);
  // Many upserts with one log write and one fsync, applied on `threads` threads. Labels must be
  // distinct within the batch. Null labels allocate unused IDs while holding
  // the writer lock. Returns the logged records including the assigned IDs.
  std::vector<LogRecord> upsert_batch(const std::uint64_t* labels, const float* vectors, std::size_t n,
                                      std::size_t threads = 0);
  // Returns nothing if `label` is not present (nothing is logged).
  std::optional<LogRecord> remove(std::uint64_t label);

  // --- Replication ---
  // Replica side: applies records written by a primary, keeping their LSNs. Each batch must
  // continue exactly where this log ends (first lsn == last_lsn() + 1); a gap means this replica
  // missed writes and must be re-seeded with import_snapshot(). Durable per the sync mode.
  void apply(const std::vector<LogRecord>& records);
  // Primary side: every record after `lsn`, if the log still holds all of them (a checkpoint may
  // have folded older ones into the snapshot); otherwise nothing, and a snapshot must be shipped.
  std::optional<std::vector<LogRecord>> records_since(std::uint64_t lsn) const;
  // Checkpoints and returns the snapshot bytes and the LSN they contain.
  std::pair<std::uint64_t, std::string> export_snapshot();
  // Replaces all state with a snapshot taken on another node (installs it as this node's checkpoint).
  void import_snapshot(std::uint64_t lsn, const std::string& bytes);

  std::vector<SearchResult> search(const float* query, std::size_t k, const SearchOptions& options = {}) const;
  std::size_t search_into(const float* query, std::size_t k, std::uint64_t* out_labels, float* out_distances,
                          const SearchOptions& options = {}) const;
  // Filtered search under the database's read lock (safe across concurrent online compactions).
  std::vector<SearchResult> search_filtered(const float* query, std::size_t k, const std::uint64_t* allowed_labels,
                                            std::size_t n_allowed, const SearchOptions& options = {}) const;
  // Batch search (optionally filtered) holding the read lock once, compiling any filter once, and
  // writing results directly into caller buffers (labels padded with `kMissingLabel`, distances with +inf).
  void search_batch_into(const float* queries, std::size_t n_queries, std::size_t k, std::int64_t* out_labels,
                         float* out_distances, const SearchOptions& options = {},
                         const std::uint64_t* allowed_labels = nullptr, std::size_t n_allowed = 0,
                         std::size_t threads = 0) const;

  void flush();       // makes every write so far durable (SyncMode::Batch group commit)
  void checkpoint();  // snapshot + log truncation (+ compaction if many tombstones)
  // Online compaction: rebuilds the graph without tombstones off the read lock, swaps atomically,
  // and checkpoints. Returns the number of reclaimed tombstones.
  std::size_t compact(std::size_t threads = 0, bool shrink_capacity = false);
  // Diagnostics on growth, tombstones, navigation variance, and quantization error.
  IndexHealth health(std::size_t threads = 0) const;
  // Reconnects links (optionally from `first` onward / `around` them) to repair incremental arrival bias,
  // then checkpoints durably. Returns how many nodes were refined.
  std::size_t refine_links(std::size_t threads = 0, std::size_t ef = 0, std::size_t first = 0, bool around = false);
  std::size_t refine_growth(double threshold, std::size_t threads = 0, std::size_t max_nodes = 0);
  std::size_t growth_tail(double threshold) const;  // HnswIndex::growth_tail, for a dry run
  // Zero-query layer-0 in-degree distribution and arrival-starvation health stats.
  InDegreeStats in_degree_stats() const;
  // Zero-memory-overhead degree-aware bounded tail repair, checkpointed durably.
  RepairTailResult repair_tail(const RepairTailOptions& options = {});
  // Links each future insertion from this many nearby nodes it did not choose (arrival-bias mitigation).
  void set_extra_backlinks(std::size_t count);

  const RecoveryInfo& recovery() const noexcept { return recovery_; }
  std::uint64_t last_lsn() const;
  std::size_t dim() const;
  HnswParams params() const;
  std::size_t capacity() const;
  std::size_t slot_count() const;
  bool trained() const;
  std::size_t size() const;           // live vectors
  std::size_t deleted_count() const;  // tombstone slots awaiting compaction
  std::size_t memory_bytes() const;
  bool contains(std::uint64_t label) const;
  std::vector<std::uint64_t> live_labels() const;
  bool get_vector(std::uint64_t label, float* out) const;
  const HnswIndex& index() const { return *index_; }
  std::uint64_t fsync_count() const noexcept { return fsync_count_.load(std::memory_order_relaxed); }
  std::uint64_t group_commit_batches() const noexcept { return group_commit_batches_.load(std::memory_order_relaxed); }

 private:
  struct PendingWrite {
    LogRecord::Type type = LogRecord::Type::Upsert;
    std::uint64_t label = 0;
    const float* vector = nullptr;
    LogRecord result;
    bool has_result = false;
    std::exception_ptr error;
    bool done = false;
  };
  void submit_group_write(PendingWrite& req);
  Database(std::string dir, const HnswParams& params, const DatabaseOptions& options);
  void recover();
  void check_upserts(const std::uint64_t* labels, const float* vectors, std::size_t n) const;
  void append(const std::vector<std::uint8_t>& bytes, bool sync);
  void apply_upsert(std::uint64_t label, const float* vector);
  // Applies a logged record; an upsert whose vector holds a NaN or an infinity (logged by an older version)
  // is skipped and counted in recovery().skipped instead, so neither recovery nor a replica can fail on it.
  void apply_record(const LogRecord& record);
  void write_checkpoint_file(std::uint64_t lsn);
  void maybe_checkpoint();
  void checkpoint_locked();
  void compact_if_needed(bool force);
  void ensure_capacity(std::size_t extra);

  std::string dir_;
  HnswParams params_;
  DatabaseOptions options_;
  std::unique_ptr<HnswIndex> index_;
  std::string lock_key_;
  int wal_fd_ = -1;
  std::size_t wal_bytes_ = 0;
  std::uint64_t lsn_ = 0;
  std::uint64_t checkpoint_lsn_ = 0;  // everything <= this is in the snapshot, not the log
  RecoveryInfo recovery_;
  mutable std::mutex write_lock_;          // serializes writers: log order == apply order
  mutable std::shared_mutex index_lock_;   // exclusive only to swap in a compacted index
  std::mutex gc_mutex_;
  std::condition_variable gc_cv_;
  std::deque<PendingWrite*> gc_queue_;
  std::atomic<std::uint64_t> fsync_count_{0};
  std::atomic<std::uint64_t> group_commit_batches_{0};
};

// CRC-32C (Castagnoli), as used by the log records.
std::uint32_t crc32c(const void* data, std::size_t size, std::uint32_t crc = 0) noexcept;

}  // namespace epzero
