// epzero-node: a data node of the Epzero cluster. Hosts shard copies (each a durable epzero::Database)
// and serves the gRPC protocol in proto/epzero/v1/epzero.proto.
//
// Replication is primary/backup per shard. The primary logs and applies a write, forwards the
// same log records (same LSNs) to its replica and waits for it before acknowledging, so an
// acknowledged write normally lives on two machines. If the replica is down the primary keeps
// accepting writes ("replicated": false in the reply) and the replica catches up when it returns,
// from the primary's log or, if a checkpoint folded that away, from a snapshot. Epochs fence off
// stale primaries after a failover.

#include <grpcpp/grpcpp.h>

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "epzero/binary.h"
#include "epzero/database.h"
#include "epzero/multivector.h"
#include "epzero/sparse.h"
#include "epzero/v1/epzero.grpc.pb.h"

namespace fs = std::filesystem;
namespace pb = epzero::v1;
using grpc::ServerContext;
using grpc::StatusCode;
using Clock = std::chrono::steady_clock;

namespace {

struct Config {
  std::string listen = "0.0.0.0:7000";
  std::string advertise;  // address peers use to reach this node (default: listen)
  std::string name = "node";
  std::string data = "/var/lib/epzero/data";
  std::string token;       // required by Crash
  std::string auth_token;  // optional Bearer token required on every RPC (Authorization: Bearer <token>)
  std::string tls_cert;    // optional PEM certificate chain for gRPC TLS
  std::string tls_key;     // optional PEM private key for gRPC TLS
  std::string tls_ca;      // optional PEM CA bundle for dialing peer nodes over gRPC TLS
  std::string tls_server_name;  // optional TLS server name override for peer connections
  epzero::HnswParams params{.dim = 512, .metric = epzero::Metric::Cosine, .max_elements = 200'000, .M = 16,
                          .ef_construction = 128};
  epzero::SyncMode sync = epzero::SyncMode::Always;
  bool auto_grow = true;
  std::size_t multivector_dim = 0;
  bool multivector_sq8 = false;
  std::size_t min_in_sync_replicas = 0;  // >=1: reject writes if no in-sync replica is attached
};

std::string read_file_all(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read file: " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool constant_time_equal(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

// Low-level crash-safe file helpers for the append-only sidecar WAL.
namespace wal_sys {
#if defined(_WIN32)
using offset_t = long long;
inline int open(const fs::path& path, int flags) {
  return ::_wopen(path.c_str(), flags | _O_BINARY, _S_IREAD | _S_IWRITE);
}
inline long long write(int fd, const void* data, std::size_t size) {
  return ::_write(fd, data, static_cast<unsigned>(std::min<std::size_t>(size, 1u << 30)));
}
inline long long read(int fd, void* data, std::size_t size) {
  return ::_read(fd, data, static_cast<unsigned>(std::min<std::size_t>(size, 1u << 30)));
}
inline int sync(int fd) { return ::_commit(fd); }
inline int truncate(int fd, offset_t size) { return ::_chsize_s(fd, size) == 0 ? 0 : -1; }
inline offset_t seek(int fd, offset_t at) { return ::_lseeki64(fd, at, SEEK_SET); }
inline int close(int fd) { return ::_close(fd); }
#else
using offset_t = off_t;
inline int open(const fs::path& path, int flags) { return ::open(path.c_str(), flags, 0644); }
inline long long write(int fd, const void* data, std::size_t size) { return ::write(fd, data, size); }
inline long long read(int fd, void* data, std::size_t size) { return ::read(fd, data, size); }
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
#endif

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

void write_all(int fd, const void* data, std::size_t size) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  while (size > 0) {
    const long long n = write(fd, p, size);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("sidecar WAL write failed");
    }
    p += n;
    size -= static_cast<std::size_t>(n);
  }
}

void sync_fd(int fd) {
  if (sync(fd) != 0) fail("sidecar WAL fsync failed");
}

void sync_file(const fs::path& path) {
#if defined(_WIN32)
  const int fd = open(path, O_RDWR);
#else
  const int fd = open(path, O_RDONLY);
#endif
  if (fd < 0) return;
  (void)sync(fd);
  close(fd);
}

void sync_dir(const fs::path& dir) {
#if defined(_WIN32)
  (void)dir;
#else
  const int fd = open(dir, O_RDONLY | O_DIRECTORY);
  if (fd < 0) return;
  (void)sync(fd);
  close(fd);
#endif
}

std::vector<std::uint8_t> read_all(int fd, std::size_t size) {
  std::vector<std::uint8_t> out(size);
  if (seek(fd, 0) < 0) fail("sidecar WAL seek failed");
  std::size_t done = 0;
  while (done < size) {
    const long long n = read(fd, out.data() + done, size - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("sidecar WAL read failed");
    }
    if (n == 0) {
      out.resize(done);
      break;
    }
    done += static_cast<std::size_t>(n);
  }
  return out;
}
}  // namespace wal_sys

// Append-only CRC32C-framed sidecar WAL record types:
//   [u32 payload_len][u32 crc32c(payload)][u8 op][payload...]
enum class SidecarOp : std::uint8_t {
  SparseAdd = 1,       // [u64 label][u32 count][count * u32 indices][count * f32 values]
  MultiVectorAdd = 2,  // [u64 label][u32 num_tokens][u32 dim][num_tokens * dim * f32 tokens]
  BinaryAdd = 3,       // [u64 label][u32 dim][dim * f32 vector]
  Remove = 4,          // [u64 label]
};

constexpr std::size_t kSidecarWalHeaderBytes = 8;
constexpr std::size_t kSidecarWalMaxBytes = std::size_t{16} << 20;  // 16 MiB checkpoint threshold
constexpr std::size_t kSidecarWalMaxOps = 4096;                     // ops checkpoint threshold

template <typename T>
void put_pod(std::vector<std::uint8_t>& out, const T& val) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&val);
  out.insert(out.end(), p, p + sizeof(T));
}

void finalize_sidecar_frame(std::vector<std::uint8_t>& out, std::size_t frame_start) {
  const std::size_t payload_len = out.size() - frame_start - kSidecarWalHeaderBytes;
  if (payload_len > 0x7fffffffu) throw std::length_error("sidecar WAL frame exceeds size limit");
  const auto len32 = static_cast<std::uint32_t>(payload_len);
  const std::uint32_t crc = epzero::crc32c(out.data() + frame_start + kSidecarWalHeaderBytes, payload_len);
  std::memcpy(out.data() + frame_start, &len32, 4);
  std::memcpy(out.data() + frame_start + 4, &crc, 4);
}

void encode_sidecar_sparse_add(std::vector<std::uint8_t>& out, std::uint64_t label,
                               const std::uint32_t* indices, const float* values, std::size_t count) {
  const std::size_t start = out.size();
  put_pod(out, std::uint32_t{0});
  put_pod(out, std::uint32_t{0});
  put_pod(out, static_cast<std::uint8_t>(SidecarOp::SparseAdd));
  put_pod(out, label);
  put_pod(out, static_cast<std::uint32_t>(count));
  if (count > 0) {
    const auto* ip = reinterpret_cast<const std::uint8_t*>(indices);
    out.insert(out.end(), ip, ip + count * sizeof(std::uint32_t));
    const auto* vp = reinterpret_cast<const std::uint8_t*>(values);
    out.insert(out.end(), vp, vp + count * sizeof(float));
  }
  finalize_sidecar_frame(out, start);
}

void encode_sidecar_mv_add(std::vector<std::uint8_t>& out, std::uint64_t label,
                           std::uint32_t num_tokens, std::uint32_t dim, const float* tokens) {
  const std::size_t start = out.size();
  put_pod(out, std::uint32_t{0});
  put_pod(out, std::uint32_t{0});
  put_pod(out, static_cast<std::uint8_t>(SidecarOp::MultiVectorAdd));
  put_pod(out, label);
  put_pod(out, num_tokens);
  put_pod(out, dim);
  const std::size_t total = static_cast<std::size_t>(num_tokens) * dim;
  if (total > 0) {
    const auto* tp = reinterpret_cast<const std::uint8_t*>(tokens);
    out.insert(out.end(), tp, tp + total * sizeof(float));
  }
  finalize_sidecar_frame(out, start);
}

void encode_sidecar_bin_add(std::vector<std::uint8_t>& out, std::uint64_t label,
                            std::uint32_t dim, const float* vec) {
  const std::size_t start = out.size();
  put_pod(out, std::uint32_t{0});
  put_pod(out, std::uint32_t{0});
  put_pod(out, static_cast<std::uint8_t>(SidecarOp::BinaryAdd));
  put_pod(out, label);
  put_pod(out, dim);
  if (dim > 0) {
    const auto* vp = reinterpret_cast<const std::uint8_t*>(vec);
    out.insert(out.end(), vp, vp + static_cast<std::size_t>(dim) * sizeof(float));
  }
  finalize_sidecar_frame(out, start);
}

void encode_sidecar_remove(std::vector<std::uint8_t>& out, std::uint64_t label) {
  const std::size_t start = out.size();
  put_pod(out, std::uint32_t{0});
  put_pod(out, std::uint32_t{0});
  put_pod(out, static_cast<std::uint8_t>(SidecarOp::Remove));
  put_pod(out, label);
  finalize_sidecar_frame(out, start);
}

pb::Record to_proto(const epzero::LogRecord& r) {
  pb::Record out;
  out.set_type(static_cast<std::uint32_t>(r.type));
  out.set_lsn(r.lsn);
  out.set_label(r.label);
  out.mutable_vector()->Assign(r.vector.begin(), r.vector.end());
  return out;
}

epzero::LogRecord from_proto(const pb::Record& r) {
  return {static_cast<epzero::LogRecord::Type>(r.type()), r.lsn(), r.label(),
          std::vector<float>(r.vector().begin(), r.vector().end())};
}

// Role, epoch and peer survive restarts so a node comes back knowing what it was; it still waits
// for the router to confirm (Assign) before taking writes as a primary.
struct Assignment {
  pb::Role role = pb::ROLE_UNSPECIFIED;
  std::uint64_t epoch = 0;
  std::string peer;
};

class Shard {
 public:
  Shard(std::uint32_t id, const Config& config)
      : id_(id), dir_(fs::path(config.data) / ("shard-" + std::to_string(id))), sync_(config.sync) {
    epzero::DatabaseOptions options;
    options.sync = config.sync;
    options.auto_grow = config.auto_grow;
    db_ = epzero::Database::open(dir_.string(), config.params, options);
    const fs::path sp_path = dir_ / "sparse.epzero";
    sparse_ = fs::exists(sp_path) ? epzero::SparseIndex::load(sp_path.string()) : epzero::SparseIndex();
    const fs::path bin_path = dir_ / "binary.epzero";
    if (fs::exists(bin_path)) {
      binary_ = std::make_unique<epzero::BinaryIndex>(epzero::BinaryIndex::load(bin_path.string()));
    } else {
      binary_ = std::make_unique<epzero::BinaryIndex>(epzero::BinaryParams{.dim_bits = config.params.dim});
    }
    if (config.multivector_dim > 0) {
      const fs::path mv_path = dir_ / "multivector.epzero";
      if (fs::exists(mv_path)) {
        multivector_ = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorIndex::load(mv_path.string()));
      } else {
        multivector_ = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorOptions{
            .dim = config.multivector_dim, .metric = config.params.metric, .quantize_sq8 = config.multivector_sq8});
      }
    }
    open_and_replay_sidecar_wal();
    std::ifstream in(dir_ / "ASSIGNMENT");
    int role = 0;
    if (in >> role >> assignment_.epoch) {
      assignment_.role = static_cast<pb::Role>(role);
      in >> assignment_.peer;
    }
  }

  ~Shard() {
    if (sidecar_wal_fd_ >= 0) wal_sys::close(sidecar_wal_fd_);
  }

  std::uint32_t id() const { return id_; }
  epzero::Database& db() { return *db_; }
  epzero::SparseIndex& sparse() { return sparse_; }
  epzero::MultiVectorIndex* multivector() { return multivector_.get(); }
  epzero::BinaryIndex& binary() { return *binary_; }
  void save_sparse() const {
    const fs::path tmp = dir_ / "sparse.epzero.tmp";
    sparse_.save(tmp.string());
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "sparse.epzero");
  }
  void save_multivector() const {
    if (!multivector_) return;
    const fs::path tmp = dir_ / "multivector.epzero.tmp";
    multivector_->save(tmp.string());
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "multivector.epzero");
  }
  void save_binary() const {
    if (!binary_) return;
    const fs::path tmp = dir_ / "binary.epzero.tmp";
    binary_->save(tmp.string());
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "binary.epzero");
  }
  // Caller holds unique_lock(sidecar_mu).
  void append_sidecar_wal_locked(const std::vector<std::uint8_t>& bytes, std::size_t ops) {
    if (bytes.empty()) return;
    wal_sys::write_all(sidecar_wal_fd_, bytes.data(), bytes.size());
    sidecar_wal_bytes_ += bytes.size();
    sidecar_wal_ops_ += ops;
    if (sync_ == epzero::SyncMode::Always) {
      wal_sys::sync_fd(sidecar_wal_fd_);
    }
  }
  void mark_sparse_dirty_locked() noexcept { sparse_dirty_ = true; }
  void mark_multivector_dirty_locked() noexcept { mv_dirty_ = true; }
  void mark_binary_dirty_locked() noexcept { binary_dirty_ = true; }
  bool has_uncheckpointed_sidecars_locked() const noexcept {
    return sidecar_wal_bytes_ > 0 || sparse_dirty_ || mv_dirty_ || binary_dirty_;
  }
  void checkpoint_sidecars_locked(bool compact_structures = false) {
    if (compact_structures) {
      if (sparse_.size() > 0 || sparse_dirty_) {
        sparse_ = sparse_.compacted();
        sparse_dirty_ = true;
      }
      if (multivector_ && (multivector_->size() > 0 || mv_dirty_)) {
        *multivector_ = multivector_->compacted();
        mv_dirty_ = true;
      }
      if (binary_ && (binary_->size() > 0 || binary_dirty_)) {
        *binary_ = binary_->compacted();
        binary_dirty_ = true;
      }
    }
    if (sparse_dirty_) {
      save_sparse();
      sparse_dirty_ = false;
    }
    if (mv_dirty_) {
      save_multivector();
      mv_dirty_ = false;
    }
    if (binary_dirty_) {
      save_binary();
      binary_dirty_ = false;
    }
    wal_sys::sync_dir(dir_);
    reset_sidecar_wal_locked();
  }
  void maybe_checkpoint_sidecars_locked() {
    if (sidecar_wal_bytes_ >= kSidecarWalMaxBytes || sidecar_wal_ops_ >= kSidecarWalMaxOps) {
      checkpoint_sidecars_locked(false);
    }
  }
  void reset_sidecar_wal_locked() {
    if (sidecar_wal_fd_ >= 0) {
      if (wal_sys::truncate(sidecar_wal_fd_, 0) != 0) wal_sys::fail("truncate sidecars.wal");
      if (wal_sys::seek(sidecar_wal_fd_, 0) < 0) wal_sys::fail("seek sidecars.wal");
      wal_sys::sync_fd(sidecar_wal_fd_);
    }
    sidecar_wal_bytes_ = 0;
    sidecar_wal_ops_ = 0;
    sparse_dirty_ = false;
    mv_dirty_ = false;
    binary_dirty_ = false;
  }
  std::string export_sidecar_file(const char* filename) const {
    const fs::path p = dir_ / filename;
    if (!fs::exists(p)) return {};
    return read_file_all(p.string());
  }
  void import_sparse_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("sparse.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp sparse snapshot");
    }
    auto loaded = epzero::SparseIndex::load(tmp.string());
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "sparse.epzero");
    guard.active = false;
    sparse_ = std::move(loaded);
  }
  void import_multivector_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("multivector.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp multivector snapshot");
    }
    auto loaded = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorIndex::load(tmp.string()));
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "multivector.epzero");
    guard.active = false;
    multivector_ = std::move(loaded);
  }
  void import_binary_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("binary.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp binary snapshot");
    }
    auto loaded = std::make_unique<epzero::BinaryIndex>(epzero::BinaryIndex::load(tmp.string()));
    wal_sys::sync_file(tmp);
    fs::rename(tmp, dir_ / "binary.epzero");
    guard.active = false;
    binary_ = std::move(loaded);
  }
  void remove_from_sidecars(std::uint64_t label) {
    std::unique_lock slock(sidecar_mu);
    bool removed_any = false;
    if (sparse_.remove(label)) {
      removed_any = true;
      sparse_dirty_ = true;
    }
    if (multivector_ && multivector_->remove(label)) {
      removed_any = true;
      mv_dirty_ = true;
    }
    if (binary_ && binary_->remove(label)) {
      removed_any = true;
      binary_dirty_ = true;
    }
    if (removed_any) {
      std::vector<std::uint8_t> wal_buf;
      encode_sidecar_remove(wal_buf, label);
      append_sidecar_wal_locked(wal_buf, 1);
      maybe_checkpoint_sidecars_locked();
    }
  }

  std::mutex mu;                      // writes, role changes and forwarding, in log order
  mutable std::shared_mutex sidecar_mu;  // guards sparse_, multivector_, and binary_ against concurrent reads/writes
  std::condition_variable caught_up;  // signalled when a catch-up finishes
  bool force_snapshot = false;        // guarded by mu
  bool catch_up_active = false;       // guarded by mu; deduplicates per-shard catch-up threads
  std::atomic<bool> catching_up{false};
  std::atomic<bool> confirmed{false}; // the router has (re)assigned us since start
  std::atomic<bool> in_sync{false};   // primary: forwarding to replica; replica: caught up
  std::unique_ptr<pb::Node::Stub> peer_stub;

  Assignment assignment() const {
    std::lock_guard lock(assignment_mu_);
    return assignment_;
  }
  void set_assignment(const Assignment& a) {
    {
      std::lock_guard lock(assignment_mu_);
      assignment_ = a;
    }
    const fs::path temp = dir_ / "ASSIGNMENT.tmp";
    const std::string line =
        std::to_string(static_cast<int>(a.role)) + ' ' + std::to_string(a.epoch) + ' ' +
        (a.peer.empty() ? std::string("-") : a.peer) + '\n';
    const int fd = wal_sys::open(temp, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) wal_sys::fail("open " + temp.string());
    try {
      wal_sys::write_all(fd, line.data(), line.size());
      wal_sys::sync_fd(fd);
    } catch (...) {
      wal_sys::close(fd);
      throw;
    }
    wal_sys::close(fd);
    fs::rename(temp, dir_ / "ASSIGNMENT");
    wal_sys::sync_dir(dir_);
  }

 private:
  void open_and_replay_sidecar_wal() {
    const fs::path wal_path = dir_ / "sidecars.wal";
    sidecar_wal_fd_ = wal_sys::open(wal_path, O_RDWR | O_CREAT);
    if (sidecar_wal_fd_ < 0) wal_sys::fail("open " + wal_path.string());
    const auto fsize = static_cast<std::size_t>(fs::file_size(wal_path));
    const auto bytes = wal_sys::read_all(sidecar_wal_fd_, fsize);

    std::size_t pos = 0;
    std::size_t ops = 0;
    while (pos + kSidecarWalHeaderBytes <= bytes.size()) {
      std::uint32_t length = 0;
      std::uint32_t crc = 0;
      std::memcpy(&length, bytes.data() + pos, 4);
      std::memcpy(&crc, bytes.data() + pos + 4, 4);
      if (length < 9 || pos + kSidecarWalHeaderBytes + length > bytes.size()) break;
      const std::uint8_t* payload = bytes.data() + pos + kSidecarWalHeaderBytes;
      if (epzero::crc32c(payload, length) != crc) break;

      const auto op = static_cast<SidecarOp>(payload[0]);
      std::uint64_t label = 0;
      std::memcpy(&label, payload + 1, 8);
      bool ok = false;
      if (op == SidecarOp::SparseAdd && length >= 13) {
        std::uint32_t count = 0;
        std::memcpy(&count, payload + 9, 4);
        const std::size_t expected = 13 + static_cast<std::size_t>(count) * (sizeof(std::uint32_t) + sizeof(float));
        if (expected == length) {
          std::vector<std::uint32_t> indices(count);
          std::vector<float> values(count);
          if (count > 0) {
            std::memcpy(indices.data(), payload + 13, count * sizeof(std::uint32_t));
            std::memcpy(values.data(), payload + 13 + count * sizeof(std::uint32_t), count * sizeof(float));
          }
          sparse_.add(label, indices.data(), values.data(), count);
          sparse_dirty_ = true;
          ok = true;
        }
      } else if (op == SidecarOp::MultiVectorAdd && length >= 17) {
        std::uint32_t num_tokens = 0;
        std::uint32_t dim = 0;
        std::memcpy(&num_tokens, payload + 9, 4);
        std::memcpy(&dim, payload + 13, 4);
        const std::size_t floats = static_cast<std::size_t>(num_tokens) * dim;
        const std::size_t expected = 17 + floats * sizeof(float);
        if (expected == length && num_tokens > 0 && dim > 0) {
          if (multivector_ && multivector_->dim() == dim) {
            std::vector<float> tokens(floats);
            std::memcpy(tokens.data(), payload + 17, floats * sizeof(float));
            multivector_->add(label, tokens.data(), num_tokens);
            mv_dirty_ = true;
          }
          ok = true;
        }
      } else if (op == SidecarOp::BinaryAdd && length >= 13) {
        std::uint32_t dim = 0;
        std::memcpy(&dim, payload + 9, 4);
        const std::size_t expected = 13 + static_cast<std::size_t>(dim) * sizeof(float);
        if (expected == length && dim > 0) {
          if (binary_ && binary_->dim_bits() == dim) {
            std::vector<float> vec(dim);
            std::memcpy(vec.data(), payload + 13, dim * sizeof(float));
            binary_->add_float(label, vec.data(), dim);
            binary_dirty_ = true;
          }
          ok = true;
        }
      } else if (op == SidecarOp::Remove && length == 9) {
        if (sparse_.remove(label)) sparse_dirty_ = true;
        if (multivector_ && multivector_->remove(label)) mv_dirty_ = true;
        if (binary_ && binary_->remove(label)) binary_dirty_ = true;
        ok = true;
      }
      if (!ok) break;
      pos += kSidecarWalHeaderBytes + length;
      ++ops;
    }

    if (pos < bytes.size()) {
      if (wal_sys::truncate(sidecar_wal_fd_, static_cast<wal_sys::offset_t>(pos)) != 0) {
        wal_sys::fail("truncate " + wal_path.string());
      }
      wal_sys::sync_fd(sidecar_wal_fd_);
    }
    if (wal_sys::seek(sidecar_wal_fd_, static_cast<wal_sys::offset_t>(pos)) < 0) {
      wal_sys::fail("seek " + wal_path.string());
    }
    sidecar_wal_bytes_ = pos;
    sidecar_wal_ops_ = ops;
  }

  std::uint32_t id_;
  fs::path dir_;
  epzero::SyncMode sync_;
  std::unique_ptr<epzero::Database> db_;
  epzero::SparseIndex sparse_;
  std::unique_ptr<epzero::MultiVectorIndex> multivector_;
  std::unique_ptr<epzero::BinaryIndex> binary_;
  int sidecar_wal_fd_ = -1;
  std::size_t sidecar_wal_bytes_ = 0;
  std::size_t sidecar_wal_ops_ = 0;
  bool sparse_dirty_ = false;
  bool mv_dirty_ = false;
  bool binary_dirty_ = false;
  mutable std::mutex assignment_mu_;
  Assignment assignment_;
};

class NodeService final : public pb::Node::Service {
 public:
  explicit NodeService(Config config) : config_(std::move(config)), started_(now_ms()) {
    // Re-open every shard this node held before a restart.
    if (fs::exists(config_.data)) {
      for (const auto& entry : fs::directory_iterator(config_.data)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("shard-")) shard(static_cast<std::uint32_t>(std::stoul(name.substr(6))), true);
      }
    }
  }

  ~NodeService() override {
    std::vector<CatchUpTask> tasks;
    {
      std::lock_guard lock(catch_up_threads_mu_);
      stopping_.store(true, std::memory_order_release);
      tasks.swap(catch_up_threads_);
    }
    stop_cv_.notify_all();
    for (auto& task : tasks) {
      if (task.thread.joinable()) task.thread.join();
    }
  }

  grpc::Status check_auth(const ServerContext* ctx) const {
    if (config_.auth_token.empty()) return grpc::Status::OK;
    if (ctx == nullptr) return {StatusCode::UNAUTHENTICATED, "missing auth context"};
    const auto& md = ctx->client_metadata();
    const auto it = md.find("authorization");
    if (it == md.end()) return {StatusCode::UNAUTHENTICATED, "missing authorization header"};
    const std::string expected = "Bearer " + config_.auth_token;
    const std::string_view got(it->second.data(), it->second.size());
    if (!constant_time_equal(got, expected)) return {StatusCode::UNAUTHENTICATED, "invalid bearer token"};
    return grpc::Status::OK;
  }

  grpc::Status Upsert(ServerContext* ctx, const pb::UpsertRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    const std::size_t n = static_cast<std::size_t>(req->labels_size());
    if (n == 0 || static_cast<std::size_t>(req->vectors_size()) != n * dim) {
      return {StatusCode::INVALID_ARGUMENT, "expected labels.size() * dim vector values"};
    }
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && (!s->in_sync || !s->peer_stub)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    try {
      if (!s->db().trained()) {
        s->db().train(req->vectors().data(), n);
      }
      std::vector<epzero::LogRecord> records;
      if (n == 1) {
        records.push_back(s->db().upsert(req->labels(0), req->vectors().data()));
      } else {
        records = s->db().upsert_batch(req->labels().data(), req->vectors().data(), n);
      }
      reply->set_lsn(s->db().last_lsn());
      reply->set_replicated(forward(*s, records));
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::length_error& e) {
      return {StatusCode::RESOURCE_EXHAUSTED, e.what()};
    } catch (const std::logic_error& e) {
      return {StatusCode::FAILED_PRECONDITION, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Remove(ServerContext* ctx, const pb::RemoveRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && (!s->in_sync || !s->peer_stub)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    try {
      const auto record = s->db().remove(req->label());
      s->remove_from_sidecars(req->label());
      reply->set_lsn(s->db().last_lsn());
      reply->set_replicated(record ? forward(*s, {*record}) : true);
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Search(ServerContext* ctx, const pb::SearchRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (static_cast<std::size_t>(req->query_size()) != config_.params.dim) {
      return {StatusCode::INVALID_ARGUMENT, "query has the wrong dimension"};
    }
    for (float v : req->query()) {
      if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "query contains non-finite value"};
    }
    try {
      epzero::SearchStats stats;
      const auto start = Clock::now();
      const auto hits = s->db().search(req->query().data(), std::max(1u, req->k()),
                                       {.ef = std::max<std::size_t>(req->ef(), 16), .stats = &stats});
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      reply->set_distance_computations(stats.distance_computations);
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Replicate(ServerContext* ctx, const pb::ReplicateRequest* req, pb::ReplicateReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    // A forward can race with our own catch-up; wait for it rather than report a gap.
    s->caught_up.wait_for(lock, std::chrono::seconds(20), [&] { return !s->catching_up; });
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_REPLICA || req->epoch() != a.epoch) {
      return {StatusCode::FAILED_PRECONDITION, "not a replica in this epoch"};
    }
    std::vector<epzero::LogRecord> records;
    records.reserve(static_cast<std::size_t>(req->records_size()));
    for (const auto& r : req->records()) records.push_back(from_proto(r));
    try {
      s->db().apply(records);
      for (const auto& r : records) {
        if (r.type == epzero::LogRecord::Type::Remove) s->remove_from_sidecars(r.label);
      }
    } catch (const std::exception& e) {
      s->in_sync = false;
      lock.unlock();
      catch_up_async(s->id());
      return {StatusCode::OUT_OF_RANGE, e.what()};  // gap: the primary stops forwarding until we fetch
    }
    reply->set_lsn(s->db().last_lsn());
    return grpc::Status::OK;
  }

  grpc::Status Fetch(ServerContext* ctx, const pb::FetchRequest* req, pb::FetchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_PRIMARY || req->epoch() != a.epoch || req->replica_address() != a.peer) {
      return {StatusCode::FAILED_PRECONDITION, "not this replica's primary in this epoch"};
    }
    try {
      std::optional<std::vector<epzero::LogRecord>> records;
      if (!req->force_snapshot() && req->after_lsn() <= s->db().last_lsn()) records = s->db().records_since(req->after_lsn());
      if (records) {
        for (const auto& r : *records) *reply->add_records() = to_proto(r);
      } else {
        auto [lsn, bytes] = s->db().export_snapshot();
        reply->set_has_snapshot(true);
        reply->set_snapshot_lsn(lsn);
        reply->set_snapshot(std::move(bytes));
      }
      {
        std::unique_lock slock(s->sidecar_mu);
        if (s->has_uncheckpointed_sidecars_locked()) s->checkpoint_sidecars_locked(false);
        if (auto sp = s->export_sidecar_file("sparse.epzero"); !sp.empty()) reply->set_sparse_snapshot(std::move(sp));
        if (auto mv = s->export_sidecar_file("multivector.epzero"); !mv.empty()) reply->set_multivector_snapshot(std::move(mv));
        if (auto bn = s->export_sidecar_file("binary.epzero"); !bn.empty()) reply->set_binary_snapshot(std::move(bn));
      }
      // From here on every write is forwarded; it queues behind the replica applying this reply.
      s->in_sync = true;
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Assign(ServerContext* ctx, const pb::AssignRequest* req, pb::AssignReply*) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    try {
      Shard* s = shard(req->shard(), true);
      bool start_catch_up = false;
      {
        std::unique_lock lock(s->mu);
        const Assignment previous = s->assignment();
        if (req->epoch() < previous.epoch) return {StatusCode::FAILED_PRECONDITION, "stale epoch"};
        s->set_assignment({req->role(), req->epoch(), req->peer()});
        s->confirmed = true;
        s->in_sync = false;
        s->peer_stub = req->peer().empty() ? nullptr : stub(req->peer());
        if (req->role() == pb::ROLE_REPLICA) {
          // An ex-primary may hold acknowledged-only-locally writes the new primary never saw.
          s->force_snapshot = s->force_snapshot || (previous.role == pb::ROLE_PRIMARY && previous.epoch < req->epoch());
          start_catch_up = true;
        }
      }
      if (start_catch_up) catch_up_async(s->id());
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Status(ServerContext* ctx, const pb::StatusRequest*, pb::StatusReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    try {
      reply->set_node(config_.name);
      reply->set_started_unix_ms(started_);
      reply->set_simd(std::string(epzero::to_string(epzero::active_simd_level())));
      std::shared_lock lock(shards_mu_);
      for (const auto& [id, s] : shards_) {
        auto* out = reply->add_shards();
        out->set_shard(id);
        const Assignment a = s->assignment();
        out->set_role(s->confirmed.load(std::memory_order_acquire) ? a.role : pb::ROLE_UNSPECIFIED);
        out->set_epoch(a.epoch);
        out->set_peer(a.peer);
        out->set_lsn(s->db().last_lsn());
        out->set_vectors(s->db().size());
        out->set_in_sync(s->in_sync.load(std::memory_order_acquire) && !s->catching_up.load(std::memory_order_acquire));
      }
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Crash(ServerContext*, const pb::CrashRequest* req, pb::CrashReply*) override {
    if (config_.token.empty() || req->token() != config_.token) return {StatusCode::PERMISSION_DENIED, "bad token"};
    std::cerr << "chaos: crashing on request\n";
    std::thread([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the reply leave
      std::_Exit(137);                                              // no destructors, no flush: a crash
    }).detach();
    return grpc::Status::OK;
  }

  grpc::Status Health(ServerContext* ctx, const pb::HealthRequest* req, pb::HealthReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    try {
      const auto h = s->db().health(req->threads());
      reply->set_live(h.live);
      reply->set_deleted(h.deleted);
      reply->set_growth(static_cast<float>(h.growth));
      reply->set_nav_variance_built(static_cast<float>(h.nav_variance_built));
      reply->set_nav_variance_now(static_cast<float>(h.nav_variance_now));
      reply->set_code_error(static_cast<float>(h.code_error));
      std::string advice;
      for (std::size_t i = 0; i < h.advice.size(); ++i) {
        if (i > 0) advice += "; ";
        advice += h.advice[i];
      }
      reply->set_advice(std::move(advice));
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Compact(ServerContext* ctx, const pb::CompactRequest* req, pb::CompactReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      reply->set_removed(s->db().compact(req->threads(), req->shrink_capacity()));
      std::unique_lock slock(s->sidecar_mu);
      s->checkpoint_sidecars_locked(/*compact_structures=*/true);
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status RetrainNav(ServerContext* ctx, const pb::RetrainNavRequest* req, pb::RetrainNavReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      s->db().retrain_nav(req->nav_dim(), req->threads());
      reply->set_lsn(s->db().last_lsn());
    } catch (const std::exception& e) {
      return {StatusCode::FAILED_PRECONDITION, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status RefineLinks(ServerContext* ctx, const pb::RefineLinksRequest* req, pb::RefineLinksReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      reply->set_updated(s->db().refine_links(req->threads(), req->ef(), req->first(), req->around()));
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertSparse(ServerContext* ctx, const pb::UpsertSparseRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      try {
        std::vector<std::uint8_t> wal_buf;
        for (const auto& item : req->items()) {
          if (item.indices_size() != item.values_size()) {
            return {StatusCode::INVALID_ARGUMENT, "sparse indices and values must have equal length"};
          }
          for (float v : item.values()) {
            if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "sparse value is not finite"};
          }
          encode_sidecar_sparse_add(wal_buf, item.label(), item.indices().data(), item.values().data(),
                                    static_cast<std::size_t>(item.indices_size()));
        }
        s->append_sidecar_wal_locked(wal_buf, static_cast<std::size_t>(req->items_size()));
        for (const auto& item : req->items()) {
          s->sparse().add(item.label(), item.indices().data(), item.values().data(),
                          static_cast<std::size_t>(item.indices_size()));
        }
        if (req->items_size() > 0) {
          s->mark_sparse_dirty_locked();
          s->maybe_checkpoint_sidecars_locked();
        }
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (const auto& item : req->items()) *sreq.add_sparse_items() = item;
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchSparse(ServerContext* ctx, const pb::SearchSparseRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (req->indices_size() != req->values_size()) {
      return {StatusCode::INVALID_ARGUMENT, "sparse query indices and values must have equal length"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->sparse().search_filtered(req->indices().data(), req->values().data(),
                                                          static_cast<std::size_t>(req->indices_size()), k,
                                                          req->allowed_labels().data(),
                                                          static_cast<std::size_t>(req->allowed_labels_size()))
                            : s->sparse().search(req->indices().data(), req->values().data(),
                                                 static_cast<std::size_t>(req->indices_size()), k);
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertMultiVector(ServerContext* ctx, const pb::UpsertMultiVectorRequest* req,
                                 pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (!s->multivector()) return {StatusCode::FAILED_PRECONDITION, "node started without --multivector-dim"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      const std::size_t mv_dim = s->multivector()->dim();
      try {
        std::vector<std::uint8_t> wal_buf;
        for (const auto& item : req->items()) {
          if (item.num_tokens() == 0 || static_cast<std::size_t>(item.tokens_size()) != item.num_tokens() * mv_dim) {
            return {StatusCode::INVALID_ARGUMENT, "multivector tokens length must equal num_tokens * mv_dim"};
          }
          for (float v : item.tokens()) {
            if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "multivector token is not finite"};
          }
          encode_sidecar_mv_add(wal_buf, item.label(), item.num_tokens(), static_cast<std::uint32_t>(mv_dim),
                                item.tokens().data());
        }
        s->append_sidecar_wal_locked(wal_buf, static_cast<std::size_t>(req->items_size()));
        for (const auto& item : req->items()) {
          s->multivector()->add(item.label(), item.tokens().data(), item.num_tokens());
        }
        if (req->items_size() > 0) {
          s->mark_multivector_dirty_locked();
          s->maybe_checkpoint_sidecars_locked();
        }
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (const auto& item : req->items()) *sreq.add_multivector_items() = item;
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchMultiVector(ServerContext* ctx, const pb::SearchMultiVectorRequest* req,
                                 pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (!s->multivector()) return {StatusCode::FAILED_PRECONDITION, "node started without --multivector-dim"};
    const std::size_t mv_dim = s->multivector()->dim();
    if (req->num_tokens() == 0 || static_cast<std::size_t>(req->query_tokens_size()) != req->num_tokens() * mv_dim) {
      return {StatusCode::INVALID_ARGUMENT, "multivector query_tokens length must equal num_tokens * mv_dim"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->multivector()->search_filtered(req->query_tokens().data(), req->num_tokens(), k,
                                                                req->allowed_labels().data(),
                                                                static_cast<std::size_t>(req->allowed_labels_size()))
                            : s->multivector()->search(req->query_tokens().data(), req->num_tokens(), k,
                                                       req->candidate_docs());
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertBinary(ServerContext* ctx, const pb::UpsertBinaryRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    const std::size_t n = static_cast<std::size_t>(req->labels_size());
    if (static_cast<std::size_t>(req->vectors_size()) != n * dim) {
      return {StatusCode::INVALID_ARGUMENT, "binary vectors length must equal labels.size() * dim"};
    }
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      try {
        std::vector<std::uint8_t> wal_buf;
        for (std::size_t i = 0; i < n; ++i) {
          encode_sidecar_bin_add(wal_buf, req->labels(static_cast<int>(i)), static_cast<std::uint32_t>(dim),
                                 req->vectors().data() + i * dim);
        }
        s->append_sidecar_wal_locked(wal_buf, n);
        for (std::size_t i = 0; i < n; ++i) {
          s->binary().add_float(req->labels(static_cast<int>(i)), req->vectors().data() + i * dim, dim);
        }
        if (n > 0) {
          s->mark_binary_dirty_locked();
          s->maybe_checkpoint_sidecars_locked();
        }
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (std::size_t i = 0; i < n; ++i) sreq.add_binary_labels(req->labels(static_cast<int>(i)));
    for (int i = 0; i < req->vectors_size(); ++i) sreq.add_binary_vectors(req->vectors(i));
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchBinary(ServerContext* ctx, const pb::SearchBinaryRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    if (static_cast<std::size_t>(req->query_size()) != dim) {
      return {StatusCode::INVALID_ARGUMENT, "binary query has the wrong dimension"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    const auto ef = std::max<std::size_t>(req->ef(), 16);
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->binary().search_filtered_float(req->query().data(), dim, k,
                                                                req->allowed_labels().data(),
                                                                static_cast<std::size_t>(req->allowed_labels_size()), ef)
                            : s->binary().search_float(req->query().data(), dim, k, ef);
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status ReplicateSidecar(ServerContext* ctx, const pb::ReplicateSidecarRequest* req,
                                pb::ReplicateSidecarReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    s->caught_up.wait_for(lock, std::chrono::seconds(20), [&] { return !s->catching_up; });
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_REPLICA || req->epoch() != a.epoch) {
      return {StatusCode::FAILED_PRECONDITION, "not a replica in this epoch"};
    }
    std::uint64_t applied = 0;
    std::unique_lock sidecar_lock(s->sidecar_mu);
    try {
      std::vector<std::uint8_t> wal_buf;
      if (req->sparse_items_size() > 0) {
        for (const auto& item : req->sparse_items()) {
          if (item.indices_size() != item.values_size()) {
            return {StatusCode::INVALID_ARGUMENT, "sparse indices and values length mismatch"};
          }
          for (float v : item.values()) {
            if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "sparse value is not finite"};
          }
          encode_sidecar_sparse_add(wal_buf, item.label(), item.indices().data(), item.values().data(),
                                    static_cast<std::size_t>(item.indices_size()));
        }
      }
      if (req->multivector_items_size() > 0 && s->multivector()) {
        const std::size_t mv_dim = s->multivector()->dim();
        for (const auto& item : req->multivector_items()) {
          if (item.num_tokens() == 0 || static_cast<std::size_t>(item.tokens_size()) != item.num_tokens() * mv_dim) {
            return {StatusCode::INVALID_ARGUMENT, "multivector tokens length mismatch"};
          }
          for (float v : item.tokens()) {
            if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "multivector token is not finite"};
          }
          encode_sidecar_mv_add(wal_buf, item.label(), item.num_tokens(), static_cast<std::uint32_t>(mv_dim),
                                item.tokens().data());
        }
      }
      if (req->binary_labels_size() > 0) {
        const std::size_t dim = config_.params.dim;
        const std::size_t n = static_cast<std::size_t>(req->binary_labels_size());
        if (static_cast<std::size_t>(req->binary_vectors_size()) != n * dim) {
          return {StatusCode::INVALID_ARGUMENT, "binary vectors length mismatch"};
        }
        for (std::size_t i = 0; i < n; ++i) {
          encode_sidecar_bin_add(wal_buf, req->binary_labels(static_cast<int>(i)), static_cast<std::uint32_t>(dim),
                                 req->binary_vectors().data() + i * dim);
        }
      }
      const std::size_t total_ops =
          static_cast<std::size_t>(req->sparse_items_size()) +
          (s->multivector() ? static_cast<std::size_t>(req->multivector_items_size()) : 0) +
          static_cast<std::size_t>(req->binary_labels_size());
      s->append_sidecar_wal_locked(wal_buf, total_ops);

      if (req->sparse_items_size() > 0) {
        for (const auto& item : req->sparse_items()) {
          s->sparse().add(item.label(), item.indices().data(), item.values().data(),
                          static_cast<std::size_t>(item.indices_size()));
          ++applied;
        }
        s->mark_sparse_dirty_locked();
      }
      if (req->multivector_items_size() > 0 && s->multivector()) {
        for (const auto& item : req->multivector_items()) {
          s->multivector()->add(item.label(), item.tokens().data(), item.num_tokens());
          ++applied;
        }
        s->mark_multivector_dirty_locked();
      }
      if (req->binary_labels_size() > 0) {
        const std::size_t dim = config_.params.dim;
        const std::size_t n = static_cast<std::size_t>(req->binary_labels_size());
        for (std::size_t i = 0; i < n; ++i) {
          s->binary().add_float(req->binary_labels(static_cast<int>(i)), req->binary_vectors().data() + i * dim, dim);
          ++applied;
        }
        s->mark_binary_dirty_locked();
      }
      if (applied > 0) s->maybe_checkpoint_sidecars_locked();
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    reply->set_applied(applied);
    return grpc::Status::OK;
  }

 private:
  static std::uint64_t now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
  }

  void attach_auth(grpc::ClientContext& ctx) const {
    if (!config_.auth_token.empty()) {
      ctx.AddMetadata("authorization", "Bearer " + config_.auth_token);
    }
  }

  std::unique_ptr<pb::Node::Stub> stub(const std::string& address) {
    grpc::ChannelArguments args;
    args.SetMaxReceiveMessageSize(256 << 20);  // match server limit so >4 MiB snapshot Fetch succeeds
    args.SetMaxSendMessageSize(256 << 20);
    std::shared_ptr<grpc::ChannelCredentials> creds = grpc::InsecureChannelCredentials();
    if (!config_.tls_ca.empty()) {
      grpc::SslCredentialsOptions opts;
      opts.pem_root_certs = read_file_all(config_.tls_ca);
      creds = grpc::SslCredentials(opts);
      if (!config_.tls_server_name.empty()) {
        args.SetSslTargetNameOverride(config_.tls_server_name);
      }
    }
    return pb::Node::NewStub(grpc::CreateCustomChannel(address, creds, args));
  }

  Shard* shard(std::uint32_t id, bool create) {
    {
      std::shared_lock lock(shards_mu_);
      if (auto it = shards_.find(id); it != shards_.end()) return it->second.get();
    }
    if (!create) return nullptr;
    std::unique_lock lock(shards_mu_);
    auto& slot = shards_[id];
    if (!slot) slot = std::make_unique<Shard>(id, config_);
    return slot.get();
  }

  grpc::Status check_primary(Shard& s, std::uint64_t epoch) {
    const Assignment a = s.assignment();
    if (!s.confirmed || a.role != pb::ROLE_PRIMARY) return {StatusCode::FAILED_PRECONDITION, "not the primary"};
    if (epoch != a.epoch) return {StatusCode::FAILED_PRECONDITION, "stale epoch"};
    return grpc::Status::OK;
  }

  // Caller holds s.mu. Returns whether the replica applied the records.
  bool forward(Shard& s, const std::vector<epzero::LogRecord>& records) {
    if (!s.peer_stub || !s.in_sync) return false;
    pb::ReplicateRequest req;
    req.set_shard(s.id());
    req.set_epoch(s.assignment().epoch);
    for (const auto& r : records) *req.add_records() = to_proto(r);
    grpc::ClientContext ctx;
    attach_auth(ctx);
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(3));
    pb::ReplicateReply reply;
    const auto status = s.peer_stub->Replicate(&ctx, req, &reply);
    if (!status.ok()) s.in_sync = false;  // degraded until the replica fetches again
    return status.ok();
  }

  // Caller holds s.mu. Returns whether the replica applied the sidecar update.
  bool forward_sidecar(Shard& s, const pb::ReplicateSidecarRequest& req) {
    if (!s.peer_stub || !s.in_sync) return false;
    grpc::ClientContext ctx;
    attach_auth(ctx);
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    pb::ReplicateSidecarReply reply;
    const auto status = s.peer_stub->ReplicateSidecar(&ctx, req, &reply);
    if (!status.ok()) s.in_sync = false;
    return status.ok();
  }

  // Replica: pull what we missed from the primary, retrying until caught up or reassigned.
  void catch_up_async(std::uint32_t id) {
    Shard* s = shard(id, false);
    if (!s) return;
    {
      std::unique_lock lock(s->mu);
      if (s->catch_up_active || stopping_.load(std::memory_order_acquire)) return;
      s->catch_up_active = true;
    }
    std::lock_guard tlock(catch_up_threads_mu_);
    // Reap completed catch-up threads so long-lived nodes do not accumulate finished thread handles.
    for (auto it = catch_up_threads_.begin(); it != catch_up_threads_.end();) {
      if (it->done->load(std::memory_order_acquire)) {
        if (it->thread.joinable()) it->thread.join();
        it = catch_up_threads_.erase(it);
      } else {
        ++it;
      }
    }
    if (stopping_.load(std::memory_order_acquire)) {
      std::unique_lock lock(s->mu);
      s->catch_up_active = false;
      return;
    }
    auto done = std::make_shared<std::atomic<bool>>(false);
    catch_up_threads_.push_back({std::thread([this, id, s, done] {
      struct ActiveGuard {
        Shard* s;
        std::shared_ptr<std::atomic<bool>> done;
        // Assign() can invalidate a completed fetch as soon as mu is released.
        // Retire this worker before unlocking, or Assign may see it as active
        // and skip the only catch-up request for the new assignment.
        bool retired = false;
        void retire_locked() {
          s->catching_up = false;
          s->catch_up_active = false;
          retired = true;
        }
        ~ActiveGuard() {
          if (!retired) {
            std::unique_lock lock(s->mu);
            retire_locked();
          }
          s->caught_up.notify_all();
          done->store(true, std::memory_order_release);
        }
      } active_guard{s, done};

      for (int attempt = 0; attempt < 600 && !stopping_.load(std::memory_order_acquire); ++attempt) {
        pb::FetchRequest req;
        Assignment a;
        std::unique_ptr<pb::Node::Stub> primary;
        {
          std::unique_lock lock(s->mu);
          a = s->assignment();
          if (a.role != pb::ROLE_REPLICA || a.peer.empty() || s->in_sync) {
            active_guard.retire_locked();
            return;
          }
          s->catching_up = true;
          req.set_shard(id);
          req.set_epoch(a.epoch);
          req.set_after_lsn(s->db().last_lsn());
          req.set_replica_address(config_.advertise);
          req.set_force_snapshot(s->force_snapshot);
          primary = stub(a.peer);
        }
        // The RPC runs without our lock: the primary may be blocked forwarding to us.
        grpc::ClientContext ctx;
        attach_auth(ctx);
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60));
        pb::FetchReply reply;
        const auto status = primary->Fetch(&ctx, req, &reply);
        bool caught = false;
        {
          std::unique_lock lock(s->mu);
          if (stopping_.load(std::memory_order_acquire)) return;
          const Assignment current = s->assignment();
          const bool still_same =
              current.role == pb::ROLE_REPLICA && current.epoch == a.epoch && current.peer == a.peer;
          try {
            if (status.ok() && still_same) {
              if (reply.has_snapshot()) s->db().import_snapshot(reply.snapshot_lsn(), reply.snapshot());
              std::vector<epzero::LogRecord> records;
              for (const auto& r : reply.records()) records.push_back(from_proto(r));
              s->db().apply(records);
              {
                std::unique_lock slock(s->sidecar_mu);
                bool imported_any = false;
                if (!reply.sparse_snapshot().empty()) {
                  s->import_sparse_snapshot(reply.sparse_snapshot());
                  imported_any = true;
                }
                if (!reply.multivector_snapshot().empty()) {
                  s->import_multivector_snapshot(reply.multivector_snapshot());
                  imported_any = true;
                }
                if (!reply.binary_snapshot().empty()) {
                  s->import_binary_snapshot(reply.binary_snapshot());
                  imported_any = true;
                }
                if (imported_any) s->reset_sidecar_wal_locked();
              }
              s->force_snapshot = false;
              s->in_sync = true;
              caught = true;
            }
          } catch (const std::exception& e) {
            std::cerr << "shard " << id << ": catch-up failed: " << e.what() << '\n';
            s->force_snapshot = true;  // start over from a snapshot next time
          }
          s->catching_up = false;
          if (caught) active_guard.retire_locked();
        }
        s->caught_up.notify_all();
        if (caught) {
          std::cerr << "shard " << id << ": caught up at lsn " << s->db().last_lsn() << '\n';
          return;
        }
        std::unique_lock slock(catch_up_threads_mu_);
        stop_cv_.wait_for(slock, std::chrono::milliseconds(500),
                          [&] { return stopping_.load(std::memory_order_acquire); });
      }
    }), done});
  }

  struct CatchUpTask {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };

  Config config_;
  std::uint64_t started_;
  std::shared_mutex shards_mu_;
  std::map<std::uint32_t, std::unique_ptr<Shard>> shards_;
  std::atomic<bool> stopping_{false};
  std::mutex catch_up_threads_mu_;
  std::condition_variable stop_cv_;
  std::vector<CatchUpTask> catch_up_threads_;
};

Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--listen") c.listen = value();
    else if (arg == "--advertise") c.advertise = value();
    else if (arg == "--name") c.name = value();
    else if (arg == "--data") c.data = value();
    else if (arg == "--token-file") {
      std::ifstream in(value());
      std::getline(in, c.token);
    } else if (arg == "--dim") c.params.dim = std::stoul(value());
    else if (arg == "--max") c.params.max_elements = std::stoul(value());
    else if (arg == "--metric") {
      const std::string m = value();
      c.params.metric = m == "l2" ? epzero::Metric::L2 : m == "ip" ? epzero::Metric::InnerProduct : epzero::Metric::Cosine;
    } else if (arg == "--sync") {
      const std::string m = value();
      c.sync = m == "none" ? epzero::SyncMode::None : m == "batch" ? epzero::SyncMode::Batch : epzero::SyncMode::Always;
    } else if (arg == "--quantization") {
      const std::string q = value();
      if (q == "none") c.params.quantization = epzero::Quantization::None;
      else if (q == "sq8") c.params.quantization = epzero::Quantization::SQ8;
      else if (q == "rabitq") c.params.quantization = epzero::Quantization::RaBitQ;
      else throw std::invalid_argument("unknown quantization: " + q);
    } else if (arg == "--nav-dim") {
      c.params.nav_dim = std::stoul(value());
    } else if (arg == "--code-bits") {
      c.params.code_bits = std::stoul(value());
    } else if (arg == "--half-vectors") {
      c.params.half_vectors = true;
    } else if (arg == "--no-keep-vectors") {
      c.params.keep_vectors = false;
    } else if (arg == "--auth-token") {
      c.auth_token = value();
    } else if (arg == "--auth-token-file") {
      std::ifstream in(value());
      std::getline(in, c.auth_token);
    } else if (arg == "--tls-cert") {
      c.tls_cert = value();
    } else if (arg == "--tls-key") {
      c.tls_key = value();
    } else if (arg == "--tls-ca") {
      c.tls_ca = value();
    } else if (arg == "--tls-server-name") {
      c.tls_server_name = value();
    } else if (arg == "--no-auto-grow") {
      c.auto_grow = false;
    } else if (arg == "--multivector-dim") {
      c.multivector_dim = std::stoul(value());
    } else if (arg == "--multivector-sq8") {
      c.multivector_sq8 = true;
    } else if (arg == "--min-in-sync-replicas") {
      c.min_in_sync_replicas = std::stoul(value());
    } else {
      throw std::invalid_argument("unknown argument " + arg);
    }
  }
  if (c.advertise.empty()) c.advertise = c.listen;
  return c;
}

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }

}  // namespace

int main(int argc, char** argv) try {
  const Config config = parse(argc, argv);
  fs::create_directories(config.data);
  NodeService service(config);
  grpc::ServerBuilder builder;
  std::shared_ptr<grpc::ServerCredentials> creds = grpc::InsecureServerCredentials();
  if (!config.tls_cert.empty() || !config.tls_key.empty()) {
    if (config.tls_cert.empty() || config.tls_key.empty()) {
      throw std::invalid_argument("--tls-cert and --tls-key must both be provided");
    }
    grpc::SslServerCredentialsOptions ssl_opts;
    ssl_opts.pem_key_cert_pairs.push_back({read_file_all(config.tls_key), read_file_all(config.tls_cert)});
    creds = grpc::SslServerCredentials(ssl_opts);
  }
  builder.AddListeningPort(config.listen, creds);
  builder.SetMaxReceiveMessageSize(256 << 20);  // snapshots and batch upserts
  builder.SetMaxSendMessageSize(256 << 20);
  builder.RegisterService(&service);
  auto server = builder.BuildAndStart();
  if (!server) throw std::runtime_error("cannot listen on " + config.listen);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  std::thread shutdown_watcher([&] {
    while (!g_stop.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(5));
  });
  std::cerr << config.name << " listening on " << config.listen << " (simd " << epzero::to_string(epzero::active_simd_level())
            << ")\n";
  server->Wait();
  g_stop.store(true, std::memory_order_release);
  if (shutdown_watcher.joinable()) shutdown_watcher.join();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "epzero-node: " << e.what() << '\n';
  return 1;
}
