#include "epzero/database.h"

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "epzero/parallel.h"

namespace epzero {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHeaderBytes = 8;           // u32 length + u32 crc
constexpr std::size_t kFixedPayload = 1 + 8 + 8;  // type + lsn + label

std::array<std::uint32_t, 256> make_crc_table() {
  std::array<std::uint32_t, 256> table{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;  // reflected Castagnoli
    table[i] = c;
  }
  return table;
}

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

// File access on POSIX and on Windows (the C runtime's descriptors, always in binary mode).
namespace sys {
#if defined(_WIN32)
using offset_t = long long;
inline int open(const fs::path& path, int flags) { return ::_wopen(path.c_str(), flags | _O_BINARY, _S_IREAD | _S_IWRITE); }
inline long long write(int fd, const void* data, std::size_t size) {
  return ::_write(fd, data, static_cast<unsigned>(std::min<std::size_t>(size, 1u << 30)));
}
inline long long read(int fd, void* data, std::size_t size) {
  return ::_read(fd, data, static_cast<unsigned>(std::min<std::size_t>(size, 1u << 30)));
}
// The descriptor's position is where appends go, so a positioned read puts it back.
inline long long read_at(int fd, void* data, std::size_t size, offset_t at) {
  const offset_t was = ::_lseeki64(fd, 0, SEEK_CUR);
  if (was < 0 || ::_lseeki64(fd, at, SEEK_SET) < 0) return -1;
  const long long n = read(fd, data, size);
  return ::_lseeki64(fd, was, SEEK_SET) < 0 ? -1 : n;
}
inline int sync(int fd) { return ::_commit(fd); }
inline int truncate(int fd, offset_t size) { return ::_chsize_s(fd, size) == 0 ? 0 : -1; }
inline offset_t seek(int fd, offset_t at) { return ::_lseeki64(fd, at, SEEK_SET); }
inline int close(int fd) { return ::_close(fd); }
inline bool try_lock_exclusive(int fd) {
  const intptr_t h = ::_get_osfhandle(fd);
  if (h == -1) return false;
  OVERLAPPED ov{};
  return ::LockFileEx(reinterpret_cast<HANDLE>(h), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov) != 0;
}
#else
using offset_t = off_t;
inline int open(const fs::path& path, int flags) { return ::open(path.c_str(), flags, 0644); }
inline long long write(int fd, const void* data, std::size_t size) { return ::write(fd, data, size); }
inline long long read(int fd, void* data, std::size_t size) { return ::read(fd, data, size); }
inline long long read_at(int fd, void* data, std::size_t size, offset_t at) { return ::pread(fd, data, size, at); }
inline int sync(int fd) {
#if defined(__linux__)
  return ::fdatasync(fd);
#else
  return ::fsync(fd);
#endif
}
inline int truncate(int fd, offset_t size) { return ::ftruncate(fd, size); }
inline offset_t seek(int fd, offset_t at) { return ::lseek(fd, at, SEEK_SET); }
inline int close(int fd) { return ::close(fd); }
inline bool try_lock_exclusive(int fd) { return ::flock(fd, LOCK_EX | LOCK_NB) == 0; }
#endif

// Process-local refcounted OS advisory lock table.
// Prevents cross-process WAL corruption via kernel-enforced flock/LockFileEx (auto-released
// on crash), while keeping same-process reopen patterns (e.g. `db = Database.open(dir)`) safe
// without dropping the kernel lock during reassignment.
struct LockEntry {
  int fd = -1;
  std::size_t refs = 0;
#if !defined(_WIN32)
  pid_t pid = 0;
#endif
};

struct ProcessFileLockTable {
  std::mutex mu;
  std::unordered_map<std::string, LockEntry> entries;

  static ProcessFileLockTable& instance() {
    static auto* table = new ProcessFileLockTable();
    return *table;
  }

  std::string acquire(const fs::path& lock_path, const std::string& display_dir) {
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(lock_path, ec);
    const std::string key = ec ? lock_path.string() : canon.string();
    std::lock_guard guard(mu);
    auto it = entries.find(key);
    if (it != entries.end()) {
#if !defined(_WIN32)
      if (it->second.pid == ::getpid()) {
        ++it->second.refs;
        return key;
      }
      // Inherited across fork(): discard parent's entry and open a fresh lock fd so
      // the kernel enforces cross-process exclusion against the parent.
      entries.erase(it);
#else
      ++it->second.refs;
      return key;
#endif
    }
#if defined(_WIN32)
    const int fd = open(lock_path, O_RDWR | O_CREAT);
#else
    const int fd = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC);
#endif
    if (fd < 0) fail("open " + lock_path.string());
    if (!try_lock_exclusive(fd)) {
      close(fd);
      throw std::runtime_error(display_dir + ": database is already open by another process (.epzero.lock)");
    }
#if !defined(_WIN32)
    entries.emplace(key, LockEntry{fd, 1, ::getpid()});
#else
    entries.emplace(key, LockEntry{fd, 1});
#endif
    return key;
  }

  void release(const std::string& key) noexcept {
    if (key.empty()) return;
    std::lock_guard guard(mu);
    auto it = entries.find(key);
    if (it == entries.end()) return;
#if !defined(_WIN32)
    if (it->second.pid != ::getpid()) {
      entries.erase(it);
      return;
    }
#endif
    if (--it->second.refs == 0) {
      close(it->second.fd);
      entries.erase(it);
    }
  }
};
}  // namespace sys

void write_all(int fd, const void* data, std::size_t size) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  while (size > 0) {
    const long long n = sys::write(fd, p, size);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("write failed");
    }
    p += n;
    size -= static_cast<std::size_t>(n);
  }
}

void sync_fd(int fd) {
  if (sys::sync(fd) != 0) fail("fsync failed");
}

void sync_path(const fs::path& path, bool directory) {
#if defined(_WIN32)
  // Windows can't open a directory to flush it; NTFS journals the rename itself.
  if (directory) return;
  const int fd = sys::open(path, O_RDWR);
#else
  const int fd = sys::open(path, directory ? O_RDONLY | O_DIRECTORY : O_RDONLY);
#endif
  if (fd < 0) fail("open " + path.string());
  const int result = sys::sync(fd);
  sys::close(fd);
  if (result != 0) fail("fsync " + path.string());
}

// Writes `bytes` to `path` crash-safely: temporary file, fsync, rename, fsync the directory.
void write_file_atomically(const fs::path& path, const void* bytes, std::size_t size) {
  const fs::path temp = path.string() + ".tmp";
  const int fd = sys::open(temp, O_WRONLY | O_CREAT | O_TRUNC);
  if (fd < 0) fail("open " + temp.string());
  write_all(fd, bytes, size);
  sync_fd(fd);
  sys::close(fd);
  fs::rename(temp, path);
  sync_path(path.parent_path(), true);
}

std::vector<std::uint8_t> read_file(int fd, std::size_t size, const std::string& name) {
  std::vector<std::uint8_t> bytes(size);
  for (std::size_t done = 0; done < size;) {
    const long long n = sys::read_at(fd, bytes.data() + done, size - done, static_cast<sys::offset_t>(done));
    if (n <= 0) fail("read " + name);
    done += static_cast<std::size_t>(n);
  }
  return bytes;
}

template <typename T>
void put(std::vector<std::uint8_t>& out, const T& value) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
  out.insert(out.end(), p, p + sizeof(T));
}

// Appends one framed record: [u32 payload length][u32 crc32c(payload)][type][lsn][label][vector].
void frame(std::vector<std::uint8_t>& out, const LogRecord& record) {
  const std::size_t start = out.size();
  const auto length = static_cast<std::uint32_t>(kFixedPayload + record.vector.size() * sizeof(float));
  put(out, length);
  put(out, std::uint32_t{0});  // crc, filled in below
  put(out, static_cast<std::uint8_t>(record.type));
  put(out, record.lsn);
  put(out, record.label);
  const auto* p = reinterpret_cast<const std::uint8_t*>(record.vector.data());
  out.insert(out.end(), p, p + record.vector.size() * sizeof(float));
  const std::uint32_t crc = crc32c(out.data() + start + kHeaderBytes, length);
  std::memcpy(out.data() + start + 4, &crc, sizeof(crc));
}

// Parses records from the start of `bytes` until the first torn or corrupt one, calling
// `on_record` for each good record. Returns the length of the good prefix.
std::size_t parse_log(const std::vector<std::uint8_t>& bytes, std::size_t dim,
                      const std::function<void(LogRecord&&)>& on_record) {
  const std::size_t upsert_payload = kFixedPayload + dim * sizeof(float);
  std::size_t pos = 0;
  while (pos + kHeaderBytes <= bytes.size()) {
    std::uint32_t length, crc;
    std::memcpy(&length, bytes.data() + pos, 4);
    std::memcpy(&crc, bytes.data() + pos + 4, 4);
    if (length < kFixedPayload || length > upsert_payload || pos + kHeaderBytes + length > bytes.size()) break;
    const std::uint8_t* payload = bytes.data() + pos + kHeaderBytes;
    if (crc32c(payload, length) != crc) break;
    LogRecord record;
    record.type = static_cast<LogRecord::Type>(payload[0]);
    std::memcpy(&record.lsn, payload + 1, 8);
    std::memcpy(&record.label, payload + 9, 8);
    const bool upsert = record.type == LogRecord::Type::Upsert && length == upsert_payload;
    if (!upsert && !(record.type == LogRecord::Type::Remove && length == kFixedPayload)) break;
    if (upsert) {
      record.vector.resize(dim);
      std::memcpy(record.vector.data(), payload + kFixedPayload, dim * sizeof(float));
    }
    on_record(std::move(record));
    pos += kHeaderBytes + length;
  }
  return pos;
}

fs::path snapshot_path(const fs::path& dir, std::uint64_t lsn) {
  return dir / ("snapshot-" + std::to_string(lsn) + ".epzero");
}

void remove_other_snapshots(const fs::path& dir, const fs::path& keep) {
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().filename().string().starts_with("snapshot-") && entry.path() != keep) fs::remove(entry.path());
  }
}

}  // namespace

std::uint32_t crc32c(const void* data, std::size_t size, std::uint32_t crc) noexcept {
  static const std::array<std::uint32_t, 256> table = make_crc_table();
  const auto* p = static_cast<const std::uint8_t*>(data);
  crc = ~crc;
  for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
  return ~crc;
}

Database::Database(std::string dir, const HnswParams& params, const DatabaseOptions& options)
    : dir_(std::move(dir)), params_(params), options_(options) {}

Database::~Database() {
  if (wal_fd_ >= 0) sys::close(wal_fd_);
  sys::ProcessFileLockTable::instance().release(lock_key_);
}

std::unique_ptr<Database> Database::open(const std::string& dir, const HnswParams& params,
                                         const DatabaseOptions& options) {
  fs::create_directories(dir);
  std::unique_ptr<Database> db(new Database(dir, params, options));
  db->lock_key_ = sys::ProcessFileLockTable::instance().acquire(fs::path(dir) / ".epzero.lock", dir);
  db->recover();
  return db;
}

void Database::recover() {
  const fs::path dir(dir_);

  // 1. The current snapshot, if a checkpoint has ever completed.
  std::uint64_t snapshot_lsn = 0;
  const fs::path checkpoint = dir / "CHECKPOINT";
  if (fs::exists(checkpoint)) {
    std::uint8_t buffer[12];
    const int fd = sys::open(checkpoint, O_RDONLY);
    if (fd < 0) fail("open CHECKPOINT");
    const long long n = sys::read(fd, buffer, sizeof(buffer));
    sys::close(fd);
    std::uint32_t crc;
    std::memcpy(&snapshot_lsn, buffer, 8);
    std::memcpy(&crc, buffer + 8, 4);
    if (n != 12 || crc != crc32c(buffer, 8)) throw std::runtime_error(dir_ + ": corrupt CHECKPOINT file");
    index_ = HnswIndex::load(snapshot_path(dir, snapshot_lsn).string());
    params_ = index_->params();
    recovery_.loaded_snapshot = true;
    recovery_.snapshot_lsn = snapshot_lsn;
  } else {
    index_ = std::make_unique<HnswIndex>(params_);
  }
  lsn_ = checkpoint_lsn_ = snapshot_lsn;

  // 2. Replay the log past the snapshot, stopping at the first torn or corrupt record.
  const fs::path wal = dir / "wal.log";
  wal_fd_ = sys::open(wal, O_RDWR | O_CREAT);
  if (wal_fd_ < 0) fail("open " + wal.string());
  const auto bytes = read_file(wal_fd_, static_cast<std::size_t>(fs::file_size(wal)), wal.string());
  const std::size_t good = parse_log(bytes, params_.dim, [&](LogRecord&& record) {
    if (record.lsn <= snapshot_lsn) return;  // already in the snapshot
    const std::size_t skipped = recovery_.skipped;
    apply_record(record);
    if (recovery_.skipped == skipped) ++recovery_.replayed;
    lsn_ = std::max(lsn_, record.lsn);
  });

  // 3. Drop the torn tail so new records are appended after the last good one.
  if (good < bytes.size()) {
    recovery_.truncated_bytes = bytes.size() - good;
    if (sys::truncate(wal_fd_, static_cast<sys::offset_t>(good)) != 0) fail("truncate " + wal.string());
    sync_fd(wal_fd_);
  }
  if (sys::seek(wal_fd_, static_cast<sys::offset_t>(good)) < 0) fail("seek " + wal.string());
  wal_bytes_ = good;
}

// A write must be checked before it is logged: a logged record that then fails to apply would fail
// again on every recovery, and the database could never be opened.
void Database::check_upserts(const std::uint64_t* labels, const float* vectors, std::size_t n) const {
  // The index refuses a NaN or an infinity, so they are refused here, before the log.
  for (std::size_t i = 0; i < n * params_.dim; ++i) {
    if (!std::isfinite(vectors[i])) {
      throw std::invalid_argument("vector for label " + std::to_string(labels[i / params_.dim]) + " is not finite");
    }
  }
  std::shared_lock lock(index_lock_);
  if (!index_->trained()) throw std::logic_error("a quantized database must be trained before the first upsert");
  if (!options_.auto_grow) {
    std::size_t added = 0;
    for (std::size_t i = 0; i < n; ++i) added += index_->contains(labels[i]) ? 0 : 1;
    if (index_->live_count() + added > params_.max_elements) throw std::length_error("database is full");
  }
  if (n > 1) {
    std::vector<std::uint64_t> sorted(labels, labels + n);
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
      throw std::invalid_argument("a batch lists the same label twice");
    }
  }
}

void Database::append(const std::vector<std::uint8_t>& bytes, bool sync) {
  write_all(wal_fd_, bytes.data(), bytes.size());
  wal_bytes_ += bytes.size();
  if (sync) {
    sync_fd(wal_fd_);
    fsync_count_.fetch_add(1, std::memory_order_relaxed);
  }
}

void Database::train(const float* data, std::size_t n, std::size_t threads) {
  std::lock_guard lock(write_lock_);
  {
    std::unique_lock exclusive(index_lock_);
    index_->train(data, n, threads);
  }
  checkpoint_locked();  // the learned ranges live in the snapshot
}

void Database::retrain_nav(std::size_t new_nav_dim, std::size_t threads) {
  std::lock_guard lock(write_lock_);
  {
    std::unique_lock exclusive(index_lock_);
    index_->retrain_nav(new_nav_dim, threads);
    params_ = index_->params();
  }
  checkpoint_locked();
}

std::pair<double, double> Database::requantize(bool refine, std::size_t threads) {
  std::lock_guard lock(write_lock_);
  double before = 0.0;
  double after = 0.0;
  {
    std::unique_lock exclusive(index_lock_);
    before = index_->code_error(5000, threads);
    index_->requantize(threads);
    if (refine) index_->refine_links(threads);
    after = index_->code_error(5000, threads);
  }
  checkpoint_locked();
  return {before, after};
}

void Database::ensure_capacity(std::size_t extra) {
  if (index_->size() + extra <= params_.max_elements) return;
  compact_if_needed(/*force=*/true);
  if (index_->size() + extra <= params_.max_elements) return;
  if (!options_.auto_grow) throw std::length_error("database is full");
  std::unique_lock exclusive(index_lock_);
  const std::size_t needed = index_->size() + extra;
  if (needed > params_.max_elements) {
    const std::size_t target = std::max(needed, std::max<std::size_t>(1, params_.max_elements) * 2);
    index_->reserve(target);
    params_.max_elements = target;
  }
}

void Database::apply_upsert(std::uint64_t label, const float* vector) {
  {
    std::shared_lock lock(index_lock_);
    if (index_->size() < params_.max_elements) {
      index_->remove(label);  // replace: the old vector becomes a tombstone
      index_->add(label, vector);
      return;
    }
  }
  // Every slot is used. The old vector becomes a tombstone first, so compaction reclaims its slot too;
  // if still full and auto_grow is enabled, ensure_capacity doubles the capacity via reserve().
  {
    std::shared_lock lock(index_lock_);
    index_->remove(label);
  }
  ensure_capacity(1);
  std::shared_lock lock(index_lock_);
  index_->add(label, vector);
}

void Database::apply_record(const LogRecord& record) {
  if (record.type == LogRecord::Type::Upsert) {
    // Older versions logged vectors holding a NaN or an infinity, which the index now refuses.
    if (!std::all_of(record.vector.begin(), record.vector.end(), [](float v) { return std::isfinite(v); })) {
      ++recovery_.skipped;
      return;
    }
    apply_upsert(record.label, record.vector.data());
  } else {
    std::shared_lock lock(index_lock_);
    index_->remove(record.label);
  }
}

void Database::submit_group_write(PendingWrite& req) {
  std::unique_lock qlock(gc_mutex_);
  gc_queue_.push_back(&req);
  gc_cv_.wait(qlock, [&] { return req.done || (!gc_queue_.empty() && gc_queue_.front() == &req); });
  if (req.done) {
    qlock.unlock();
    if (req.error) std::rethrow_exception(req.error);
    return;
  }

  // Leader: release gc_mutex_ before taking write_lock_ (we remain at gc_queue_.front(),
  // so no other thread can elect itself leader while concurrently arriving writers enqueue behind us).
  qlock.unlock();
  std::unique_lock wlock(write_lock_);
  qlock.lock();
  const std::size_t limit = std::max<std::size_t>(1, options_.group_commit_max_batch);
  std::vector<PendingWrite*> batch;
  batch.reserve(std::min(limit, gc_queue_.size()));
  while (!gc_queue_.empty() && batch.size() < limit) {
    batch.push_back(gc_queue_.front());
    gc_queue_.pop_front();
  }
  qlock.unlock();

  try {
    std::vector<std::uint8_t> bytes;
    std::vector<PendingWrite*> logged;
    logged.reserve(batch.size());
    std::uint64_t next_lsn = lsn_ + 1;
    bool all_distinct_upserts = true;
    std::unordered_set<std::uint64_t> seen_labels;
    {
      std::shared_lock shared(index_lock_);
      const bool is_trained = index_->trained();
      std::unordered_set<std::uint64_t> sim_added;
      std::unordered_set<std::uint64_t> sim_removed;
      for (PendingWrite* p : batch) {
        if (p->type == LogRecord::Type::Upsert) {
          bool finite = true;
          for (std::size_t d = 0; d < params_.dim; ++d) {
            if (!std::isfinite(p->vector[d])) {
              finite = false;
              break;
            }
          }
          if (!finite) {
            p->error = std::make_exception_ptr(
                std::invalid_argument("vector for label " + std::to_string(p->label) + " is not finite"));
            continue;
          }
          if (!is_trained) {
            p->error = std::make_exception_ptr(
                std::logic_error("a quantized database must be trained before the first upsert"));
            continue;
          }
          const bool currently_present =
              (index_->contains(p->label) && !sim_removed.contains(p->label)) || sim_added.contains(p->label);
          if (!options_.auto_grow && !currently_present) {
            const std::size_t live_after = index_->live_count() + sim_added.size() - sim_removed.size() + 1;
            if (live_after > params_.max_elements) {
              p->error = std::make_exception_ptr(std::length_error("database is full"));
              continue;
            }
          }
          sim_removed.erase(p->label);
          if (!index_->contains(p->label)) sim_added.insert(p->label);
          if (!seen_labels.insert(p->label).second) all_distinct_upserts = false;
          p->result = {LogRecord::Type::Upsert, next_lsn++, p->label,
                       std::vector<float>(p->vector, p->vector + params_.dim)};
          p->has_result = true;
          frame(bytes, p->result);
          logged.push_back(p);
        } else {
          all_distinct_upserts = false;
          const bool currently_present =
              (index_->contains(p->label) && !sim_removed.contains(p->label)) || sim_added.contains(p->label);
          if (!currently_present) {
            p->has_result = false;
            continue;
          }
          sim_added.erase(p->label);
          if (index_->contains(p->label)) sim_removed.insert(p->label);
          p->result = {LogRecord::Type::Remove, next_lsn++, p->label, {}};
          p->has_result = true;
          frame(bytes, p->result);
          logged.push_back(p);
        }
      }
    }

    if (!bytes.empty()) {
      append(bytes, /*sync=*/true);
      lsn_ = next_lsn - 1;
      if (all_distinct_upserts && logged.size() >= 2) {
        {
          std::shared_lock shared(index_lock_);
          for (PendingWrite* p : logged) index_->remove(p->label);
        }
        ensure_capacity(logged.size());
        std::shared_lock shared(index_lock_);
#ifdef __EMSCRIPTEN__
        for (PendingWrite* p : logged) index_->add(p->label, p->result.vector.data());
#else
        parallel_for(0, logged.size(), 0, [&](std::size_t i) {
          index_->add(logged[i]->label, logged[i]->result.vector.data());
        });
#endif
      } else {
        for (PendingWrite* p : logged) apply_record(p->result);
      }
      maybe_checkpoint();
      group_commit_batches_.fetch_add(1, std::memory_order_relaxed);
    }
  } catch (...) {
    auto ep = std::current_exception();
    for (PendingWrite* p : batch) {
      if (!p->error) p->error = ep;
    }
  }

  qlock.lock();
  for (PendingWrite* p : batch) p->done = true;
  qlock.unlock();
  wlock.unlock();
  gc_cv_.notify_all();
  if (req.error) std::rethrow_exception(req.error);
}

LogRecord Database::upsert(std::uint64_t label, const float* vector) {
  if (options_.group_commit && options_.sync == SyncMode::Always) {
    PendingWrite req;
    req.type = LogRecord::Type::Upsert;
    req.label = label;
    req.vector = vector;
    submit_group_write(req);
    return std::move(req.result);
  }
  std::lock_guard lock(write_lock_);
  check_upserts(&label, vector, 1);
  LogRecord record{LogRecord::Type::Upsert, lsn_ + 1, label, std::vector<float>(vector, vector + params_.dim)};
  std::vector<std::uint8_t> bytes;
  frame(bytes, record);
  append(bytes, options_.sync == SyncMode::Always);
  ++lsn_;
  apply_upsert(label, vector);
  maybe_checkpoint();
  return record;
}

std::vector<LogRecord> Database::upsert_batch(const std::uint64_t* labels, const float* vectors, std::size_t n,
                                              std::size_t threads) {
  std::lock_guard lock(write_lock_);
  if (!n) return {};
  // Choose IDs under the same writer lock that orders the WAL. Compaction
  // changes slot counts and explicit labels need not be a contiguous range.
  std::vector<std::uint64_t> generated;
  if (!labels) {
    std::shared_lock shared(index_lock_);
    auto next = static_cast<std::uint64_t>(index_->size());
    generated.reserve(n);
    while (generated.size() < n) {
      if (!index_->contains(next)) generated.push_back(next);
      ++next;
    }
    labels = generated.data();
  }
  check_upserts(labels, vectors, n);

  std::vector<LogRecord> records(n);
  std::vector<std::uint8_t> bytes;
  bytes.reserve(n * (kHeaderBytes + kFixedPayload + params_.dim * sizeof(float)));
  for (std::size_t i = 0; i < n; ++i) {
    const float* v = vectors + i * params_.dim;
    records[i] = {LogRecord::Type::Upsert, lsn_ + 1 + i, labels[i], std::vector<float>(v, v + params_.dim)};
    frame(bytes, records[i]);
  }
  append(bytes, options_.sync == SyncMode::Always);  // one write; SyncMode::Batch fsyncs on flush()/checkpoint()
  lsn_ += n;

  // Replaced vectors become tombstones before any slot is reclaimed, so the batch always fits.
  {
    std::shared_lock shared(index_lock_);
    for (std::size_t i = 0; i < n; ++i) index_->remove(labels[i]);
  }
  ensure_capacity(n);
  std::shared_lock shared(index_lock_);
  parallel_for(0, n, threads, [&](std::size_t i) { index_->add(labels[i], vectors + i * params_.dim); });
  shared.unlock();
  maybe_checkpoint();
  return records;
}

std::optional<LogRecord> Database::remove(std::uint64_t label) {
  if (options_.group_commit && options_.sync == SyncMode::Always) {
    PendingWrite req;
    req.type = LogRecord::Type::Remove;
    req.label = label;
    submit_group_write(req);
    if (!req.has_result) return std::nullopt;
    return std::move(req.result);
  }
  std::lock_guard lock(write_lock_);
  {
    std::shared_lock shared(index_lock_);
    if (!index_->contains(label)) return std::nullopt;
  }
  LogRecord record{LogRecord::Type::Remove, lsn_ + 1, label, {}};
  std::vector<std::uint8_t> bytes;
  frame(bytes, record);
  append(bytes, options_.sync == SyncMode::Always);
  ++lsn_;
  apply_record(record);
  maybe_checkpoint();
  return record;
}

void Database::apply(const std::vector<LogRecord>& records) {
  if (records.empty()) return;
  std::lock_guard lock(write_lock_);
  std::vector<std::uint8_t> bytes;
  // Validate sequence numbers, dimensions, training state, and capacity BEFORE logging so a
  // rejected replication batch can never leave a poison record in wal.log.
  {
    std::shared_lock shared(index_lock_);
    bool has_valid_upsert = false;
    std::unordered_set<std::uint64_t> simulated_added;
    std::unordered_set<std::uint64_t> simulated_removed;
    for (std::size_t i = 0; i < records.size(); ++i) {
      const LogRecord& r = records[i];
      if (r.lsn != lsn_ + 1 + i) {
        throw std::runtime_error("replica out of sync: expected lsn " + std::to_string(lsn_ + 1 + i) + ", got " +
                                 std::to_string(r.lsn));
      }
      if (r.type == LogRecord::Type::Upsert) {
        if (r.vector.size() != params_.dim) {
          throw std::invalid_argument("replicated vector has the wrong dimension");
        }
        if (std::all_of(r.vector.begin(), r.vector.end(), [](float v) { return std::isfinite(v); })) {
          has_valid_upsert = true;
          simulated_removed.erase(r.label);
          if (!index_->contains(r.label)) simulated_added.insert(r.label);
        }
      } else {
        simulated_added.erase(r.label);
        if (index_->contains(r.label)) simulated_removed.insert(r.label);
      }
      frame(bytes, r);
    }
    if (has_valid_upsert && !index_->trained()) {
      throw std::logic_error("a quantized database must be trained before applying upserts");
    }
    if (!options_.auto_grow) {
      const std::size_t live_after = index_->live_count() + simulated_added.size() - simulated_removed.size();
      if (live_after > params_.max_elements) throw std::length_error("database is full");
    }
  }
  append(bytes, options_.sync == SyncMode::Always);
  for (const LogRecord& record : records) apply_record(record);
  lsn_ += records.size();
  maybe_checkpoint();
}

std::optional<std::vector<LogRecord>> Database::records_since(std::uint64_t lsn) const {
  std::lock_guard lock(write_lock_);
  if (lsn < checkpoint_lsn_) return std::nullopt;  // folded into the snapshot; ship that instead
  std::vector<LogRecord> out;
  if (lsn >= lsn_) return out;
  const auto bytes = read_file(wal_fd_, wal_bytes_, "wal.log");
  parse_log(bytes, params_.dim, [&](LogRecord&& record) {
    if (record.lsn > lsn) out.push_back(std::move(record));
  });
  return out;
}

std::pair<std::uint64_t, std::string> Database::export_snapshot() {
  std::lock_guard lock(write_lock_);
  checkpoint_locked();
  const fs::path path = snapshot_path(dir_, lsn_);
  const auto file_size = static_cast<std::size_t>(fs::file_size(path));
  std::ifstream in(path, std::ios::binary);
  std::string bytes(file_size, '\0');
  if (file_size > 0 && !in.read(bytes.data(), static_cast<std::streamsize>(file_size))) {
    throw std::runtime_error("cannot read snapshot");
  }
  return {lsn_, std::move(bytes)};
}

void Database::import_snapshot(std::uint64_t lsn, const std::string& bytes) {
  std::lock_guard lock(write_lock_);
  const fs::path dir(dir_);
  const fs::path snapshot = snapshot_path(dir, lsn);
  static std::atomic<std::uint64_t> import_seq{0};
  const fs::path temp = dir / ("import-" + std::to_string(lsn) + "-" +
                               std::to_string(import_seq.fetch_add(1, std::memory_order_relaxed)) + ".epzero.tmp");
  struct TempGuard {
    fs::path path;
    bool active = true;
    ~TempGuard() {
      if (active) {
        std::error_code ec;
        fs::remove(path, ec);
      }
    }
  } guard{temp};

  {
    const int fd = sys::open(temp, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) fail("open " + temp.string());
    try {
      write_all(fd, bytes.data(), bytes.size());
      sync_fd(fd);
    } catch (...) {
      sys::close(fd);
      throw;
    }
    sys::close(fd);
  }
  // Validate the candidate snapshot before replacing any live on-disk snapshot file.
  auto loaded = HnswIndex::load(temp.string());
  fs::rename(temp, snapshot);
  guard.active = false;
  sync_path(dir, true);
  write_checkpoint_file(lsn);

  if (sys::truncate(wal_fd_, 0) != 0) fail("truncate wal.log");
  if (sys::seek(wal_fd_, 0) < 0) fail("seek wal.log");
  sync_fd(wal_fd_);
  wal_bytes_ = 0;
  {
    std::unique_lock exclusive(index_lock_);
    index_ = std::move(loaded);
    params_ = index_->params();
  }
  lsn_ = checkpoint_lsn_ = lsn;
  remove_other_snapshots(dir, snapshot);
}

std::vector<SearchResult> Database::search(const float* query, std::size_t k, const SearchOptions& options) const {
  std::shared_lock lock(index_lock_);
  return index_->search(query, k, options);
}

std::size_t Database::search_into(const float* query, std::size_t k, std::uint64_t* out_labels, float* out_distances,
                                  const SearchOptions& options) const {
  std::shared_lock lock(index_lock_);
  return index_->search_into(query, k, out_labels, out_distances, options);
}

std::vector<SearchResult> Database::search_filtered(const float* query, std::size_t k,
                                                    const std::uint64_t* allowed_labels, std::size_t n_allowed,
                                                    const SearchOptions& options) const {
  std::shared_lock lock(index_lock_);
  const SearchFilter flt = index_->make_filter(allowed_labels, n_allowed);
  SearchOptions opts = options;
  opts.filter = &flt;
  return index_->search(query, k, opts);
}

void Database::search_batch_into(const float* queries, std::size_t n_queries, std::size_t k, std::int64_t* out_labels,
                                 float* out_distances, const SearchOptions& options,
                                 const std::uint64_t* allowed_labels, std::size_t n_allowed,
                                 std::size_t threads) const {
  std::shared_lock lock(index_lock_);
  std::optional<SearchFilter> compiled;
  SearchOptions opts = options;
  if (allowed_labels != nullptr) {
    compiled.emplace(index_->make_filter(allowed_labels, n_allowed));
    opts.filter = &*compiled;
  }
  const std::size_t dim = index_->params().dim;
  parallel_for(0, n_queries, threads, [&](std::size_t q) {
    constexpr std::size_t kStackK = 256;
    std::uint64_t stack_lbl[kStackK];
    thread_local std::vector<std::uint64_t> heap_lbl;
    std::uint64_t* lbl_buf = stack_lbl;
    if (k > kStackK) {
      heap_lbl.resize(k);
      lbl_buf = heap_lbl.data();
    }
    float* dst_dist = out_distances + q * k;
    std::int64_t* dst_lbl = out_labels + q * k;
    const std::size_t found = index_->search_into(queries + q * dim, k, lbl_buf, dst_dist, opts);
    for (std::size_t i = 0; i < found; ++i) dst_lbl[i] = static_cast<std::int64_t>(lbl_buf[i]);
    for (std::size_t i = found; i < k; ++i) {
      dst_lbl[i] = -1;
      dst_dist[i] = std::numeric_limits<float>::infinity();
    }
  });
}

void Database::flush() {
  std::lock_guard lock(write_lock_);
  sync_fd(wal_fd_);
  fsync_count_.fetch_add(1, std::memory_order_relaxed);
}

void Database::checkpoint() {
  std::lock_guard lock(write_lock_);
  checkpoint_locked();
}

std::size_t Database::compact(std::size_t threads, bool shrink_capacity) {
  std::lock_guard lock(write_lock_);
  const std::size_t before_deleted = index_->deleted_count();
  if (before_deleted == 0 && !shrink_capacity) return 0;
  // Build the compacted graph without holding index_lock_ so concurrent searches never stall.
  auto compacted = index_->compacted(threads, shrink_capacity);
  {
    std::unique_lock exclusive(index_lock_);
    index_ = std::move(compacted);
    params_ = index_->params();
  }
  checkpoint_locked();
  return before_deleted;
}

IndexHealth Database::health(std::size_t threads) const {
  std::shared_lock lock(index_lock_);
  return check_health(*index_, threads);
}

std::size_t Database::refine_links(std::size_t threads, std::size_t ef, std::size_t first, bool around) {
  std::lock_guard lock(write_lock_);
  std::size_t refined = 0;
  {
    std::unique_lock exclusive(index_lock_);
    refined = index_->refine_links(threads, ef, false, first, around);
  }
  checkpoint_locked();
  return refined;
}

std::size_t Database::growth_tail(double threshold) const {
  std::shared_lock reading(index_lock_);
  return index_->growth_tail(threshold);
}

std::size_t Database::refine_growth(double threshold, std::size_t threads, std::size_t max_nodes) {
  std::lock_guard lock(write_lock_);
  std::size_t refined;
  {
    std::unique_lock exclusive(index_lock_);
    if (!index_->growth_tail(threshold)) return 0;
    refined = index_->refine_growth(threshold, threads, max_nodes);
  }
  // A chunk containing only tombstones still advances the cursor.
  checkpoint_locked();
  return refined;
}

InDegreeStats Database::in_degree_stats() const {
  std::shared_lock reading(index_lock_);
  return index_->in_degree_stats();
}

RepairTailResult Database::repair_tail(const RepairTailOptions& options) {
  std::lock_guard lock(write_lock_);
  RepairTailResult res;
  {
    std::unique_lock exclusive(index_lock_);
    res = index_->repair_tail(options);
  }
  checkpoint_locked();
  return res;
}

void Database::set_extra_backlinks(std::size_t count) {
  std::lock_guard lock(write_lock_);
  std::unique_lock exclusive(index_lock_);
  index_->set_extra_backlinks(count);
  params_.extra_backlinks = count;
}

void Database::maybe_checkpoint() {
  if (options_.checkpoint_bytes > 0 && wal_bytes_ >= options_.checkpoint_bytes) checkpoint_locked();
}

void Database::compact_if_needed(bool force) {
  const double deleted = static_cast<double>(index_->deleted_count());
  if (deleted == 0 || (!force && deleted < options_.compact_ratio * static_cast<double>(index_->size()))) return;
  auto compacted = index_->compacted();
  std::unique_lock lock(index_lock_);  // waits for in-flight searches, then swaps
  index_ = std::move(compacted);
}

void Database::write_checkpoint_file(std::uint64_t lsn) {
  std::uint8_t buffer[12];
  std::memcpy(buffer, &lsn, 8);
  const std::uint32_t crc = crc32c(buffer, 8);
  std::memcpy(buffer + 8, &crc, 4);
  write_file_atomically(fs::path(dir_) / "CHECKPOINT", buffer, sizeof(buffer));
}

void Database::checkpoint_locked() {
  compact_if_needed(/*force=*/false);
  const fs::path dir(dir_);
  const std::uint64_t lsn = lsn_;

  // 1. New snapshot under a temporary name, fsynced, then renamed into place.
  const fs::path snapshot = snapshot_path(dir, lsn);
  const fs::path temp = dir / "snapshot.tmp";
  {
    std::shared_lock lock(index_lock_);
    index_->save(temp.string());
  }
  sync_path(temp, false);
  fs::rename(temp, snapshot);
  sync_path(dir, true);

  // 2. Atomically point CHECKPOINT at it. Before this rename a crash recovers from the old
  //    snapshot + full log; after it, from the new snapshot, skipping records it contains.
  write_checkpoint_file(lsn);
  checkpoint_lsn_ = lsn;

  // 3. The log is now redundant: truncate it, and drop older snapshots.
  if (sys::truncate(wal_fd_, 0) != 0) fail("truncate wal.log");
  if (sys::seek(wal_fd_, 0) < 0) fail("seek wal.log");
  sync_fd(wal_fd_);
  wal_bytes_ = 0;
  remove_other_snapshots(dir, snapshot);
}

std::uint64_t Database::last_lsn() const {
  std::lock_guard lock(write_lock_);
  return lsn_;
}

std::size_t Database::dim() const {
  std::shared_lock lock(index_lock_);
  return index_->params().dim;
}

HnswParams Database::params() const {
  std::shared_lock lock(index_lock_);
  return index_->params();
}

std::size_t Database::capacity() const {
  std::shared_lock lock(index_lock_);
  return index_->params().max_elements;
}

std::size_t Database::slot_count() const {
  std::shared_lock lock(index_lock_);
  return index_->size();
}

bool Database::trained() const {
  std::shared_lock lock(index_lock_);
  return index_->trained();
}

std::size_t Database::size() const {
  std::shared_lock lock(index_lock_);
  return index_->live_count();
}

std::size_t Database::deleted_count() const {
  std::shared_lock lock(index_lock_);
  return index_->deleted_count();
}

std::size_t Database::memory_bytes() const {
  std::shared_lock lock(index_lock_);
  return index_->memory_bytes();
}

bool Database::contains(std::uint64_t label) const {
  std::shared_lock lock(index_lock_);
  return index_->contains(label);
}

std::vector<std::uint64_t> Database::live_labels() const {
  std::shared_lock lock(index_lock_);
  return index_->live_labels();
}

bool Database::get_vector(std::uint64_t label, float* out) const {
  std::shared_lock lock(index_lock_);
  return index_->get_vector(label, out);
}

}  // namespace epzero
