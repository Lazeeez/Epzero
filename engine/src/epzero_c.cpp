#include "epzero/epzero_c.h"

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "epzero/database.h"
#include "epzero/hnsw.h"
#include "epzero/text.h"

#ifndef EPZERO_VERSION_STR
#define EPZERO_VERSION_STR "1.6.0"
#endif

namespace {

namespace fs = std::filesystem;

thread_local std::string g_last_error;

void clear_error() noexcept { g_last_error.clear(); }

void set_error(std::string msg) noexcept {
  try {
    g_last_error = std::move(msg);
  } catch (...) {
  }
}

int map_exception(const std::exception& e) noexcept {
  set_error(e.what());
  if (dynamic_cast<const std::invalid_argument*>(&e)) return EPZERO_ERR_INVALID_ARG;
  if (dynamic_cast<const std::length_error*>(&e)) return EPZERO_ERR_CAPACITY;
  if (dynamic_cast<const std::runtime_error*>(&e)) return EPZERO_ERR_IO;
  return EPZERO_ERR_INTERNAL;
}

char* dup_cstr(std::string_view s) noexcept {
  char* buf = static_cast<char*>(std::malloc(s.size() + 1));
  if (!buf) {
    set_error("out of memory");
    return nullptr;
  }
  if (!s.empty()) std::memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return buf;
}

fs::path utf8_path(const char* p) {
  const auto* u8 = reinterpret_cast<const char8_t*>(p);
  return fs::path(std::u8string_view(u8, std::strlen(p)));
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (c < 0x20) {
          char hex[8];
          std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
          out += hex;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

double safe_json_double(double v) noexcept { return std::isfinite(v) ? v : 0.0; }

bool parse_metric(int metric, epzero::Metric& out) {
  switch (metric) {
    case EPZERO_METRIC_L2:     out = epzero::Metric::L2;           return true;
    case EPZERO_METRIC_IP:     out = epzero::Metric::InnerProduct; return true;
    case EPZERO_METRIC_COSINE: out = epzero::Metric::Cosine;       return true;
    default:
      set_error("invalid metric: expected 0 (L2), 1 (IP), or 2 (Cosine)");
      return false;
  }
}

bool parse_sync_mode(int sync_mode, epzero::SyncMode& out) {
  switch (sync_mode) {
    case EPZERO_SYNC_ALWAYS: out = epzero::SyncMode::Always; return true;
    case EPZERO_SYNC_BATCH:  out = epzero::SyncMode::Batch;  return true;
    case EPZERO_SYNC_NONE:   out = epzero::SyncMode::None;   return true;
    default:
      set_error("invalid sync_mode: expected 0 (Always), 1 (Batch), or 2 (None)");
      return false;
  }
}

// Low-level crash-safe file helpers (matching engine/src/database.cpp).
namespace sys {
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
}  // namespace sys

[[noreturn]] void fail_errno(const std::string& what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

void write_all(int fd, const void* data, std::size_t size) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  while (size > 0) {
    const long long n = sys::write(fd, p, size);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail_errno("write failed");
    }
    if (!n) throw std::runtime_error("write made no progress");
    p += n;
    size -= static_cast<std::size_t>(n);
  }
}

void sync_fd(int fd) {
  if (sys::sync(fd) != 0) fail_errno("fsync failed");
}

void sync_dir(const fs::path& dir) {
#if defined(_WIN32)
  (void)dir;
#else
  const int fd = sys::open(dir, O_RDONLY | O_DIRECTORY);
  if (fd < 0) fail_errno("open directory for sync");
  const auto result = ::fsync(fd);
  if (sys::close(fd) != 0 || result != 0) throw std::runtime_error("directory sync failed");
#endif
}

std::vector<std::uint8_t> read_all_fd(int fd, std::size_t size) {
  std::vector<std::uint8_t> out(size);
  if (sys::seek(fd, 0) < 0) fail_errno("seek failed");
  std::size_t done = 0;
  while (done < size) {
    const long long n = sys::read(fd, out.data() + done, size - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail_errno("read failed");
    }
    if (n == 0) {
      out.resize(done);
      break;
    }
    done += static_cast<std::size_t>(n);
  }
  return out;
}

template <typename T>
void put_pod(std::vector<std::uint8_t>& out, const T& val) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&val);
  out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool get_pod(const std::uint8_t* data, std::size_t size, std::size_t& pos, T& out) noexcept {
  if (pos + sizeof(T) > size) return false;
  std::memcpy(&out, data + pos, sizeof(T));
  pos += sizeof(T);
  return true;
}

// Durable text + JSON metadata sidecar persisted in <dir>/c_docs.snap + <dir>/c_docs.wal.
struct DocEntry {
  std::string text;
  std::string metadata_json;
};

constexpr char kDocsSnapMagic[8] = {'E', 'P', 'Z', 'C', 'D', 'O', 'C', '1'};
constexpr std::uint8_t kDocOpUpsert = 1;
constexpr std::uint8_t kDocOpRemove = 2;
constexpr std::size_t kDocsWalCheckpointBytes = std::size_t{16} << 20;
constexpr std::size_t kDocsWalCheckpointOps = 4096;

void encode_doc_upsert_frame(std::vector<std::uint8_t>& out, std::uint64_t label,
                             std::string_view text, std::string_view meta) {
  const std::size_t payload_len = 1 + 8 + 4 + 4 + text.size() + meta.size();
  if (payload_len > 0x7fffffffu) throw std::length_error("document text/metadata exceeds frame size limit");
  const std::size_t start = out.size();
  put_pod(out, static_cast<std::uint32_t>(payload_len));
  put_pod(out, std::uint32_t{0});  // crc placeholder
  put_pod(out, kDocOpUpsert);
  put_pod(out, label);
  put_pod(out, static_cast<std::uint32_t>(text.size()));
  put_pod(out, static_cast<std::uint32_t>(meta.size()));
  if (!text.empty()) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(text.data());
    out.insert(out.end(), p, p + text.size());
  }
  if (!meta.empty()) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(meta.data());
    out.insert(out.end(), p, p + meta.size());
  }
  const std::uint32_t crc = epzero::crc32c(out.data() + start + 8, payload_len);
  std::memcpy(out.data() + start + 4, &crc, sizeof(crc));
}

void encode_doc_remove_frame(std::vector<std::uint8_t>& out, std::uint64_t label) {
  constexpr std::uint32_t payload_len = 1 + 8;
  const std::size_t start = out.size();
  put_pod(out, payload_len);
  put_pod(out, std::uint32_t{0});
  put_pod(out, kDocOpRemove);
  put_pod(out, label);
  const std::uint32_t crc = epzero::crc32c(out.data() + start + 8, payload_len);
  std::memcpy(out.data() + start + 4, &crc, sizeof(crc));
}

std::string format_indeg_json(const epzero::InDegreeStats& st) {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << std::setprecision(9);
  os << '{'
     << "\"live\":" << st.live << ','
     << "\"mean\":" << safe_json_double(st.mean) << ','
     << "\"min\":" << st.min << ','
     << "\"max\":" << st.max << ','
     << "\"zero_count\":" << st.zero_count << ','
     << "\"low_count\":" << st.low_count << ','
     << "\"low_frac\":" << safe_json_double(st.low_frac) << ','
     << "\"head_mean\":" << safe_json_double(st.head_mean) << ','
     << "\"tail_mean\":" << safe_json_double(st.tail_mean) << ','
     << "\"tail_ratio\":" << safe_json_double(st.tail_ratio)
     << '}';
  return os.str();
}

}  // namespace

struct epzero_index {
  std::unique_ptr<epzero::HnswIndex> index;
};

struct epzero_store {
  fs::path dir;
  epzero::SyncMode sync_mode = epzero::SyncMode::Always;
  bool enable_text = true;
  std::unique_ptr<epzero::Database> db;
  std::unique_ptr<epzero::TextIndex> text;

  mutable std::mutex write_mu;
  mutable std::shared_mutex doc_mu;
  std::unordered_map<std::uint64_t, DocEntry> docs;
  int docs_wal_fd = -1;
  std::size_t docs_wal_bytes = 0;
  std::size_t docs_wal_ops = 0;

  // A published redo file owns this batch until both journals are durable.
  // Never continue serving a handle after a partially applied batch.
  mutable std::shared_mutex batch_mu;
  bool recovery_required = false;

  void check_ready() const {
    if (recovery_required) throw std::runtime_error("interrupted batch: close and reopen the store");
  }

  void stage_batch(const std::vector<std::uint8_t>& frames, const float* vectors, std::size_t count) {
    const auto tmp = dir / "c_batch.tmp";
    const auto pending = dir / "c_batch.redo";
    if (fs::exists(pending)) throw std::runtime_error("pending batch: reopen the store");
    std::vector<std::uint8_t> bytes;
    put_pod(bytes, std::uint32_t{0x31425045});  // EPB1
    put_pod(bytes, static_cast<std::uint32_t>(db->dim()));
    put_pod(bytes, static_cast<std::uint64_t>(count));
    const auto* data = reinterpret_cast<const std::uint8_t*>(vectors);
    bytes.insert(bytes.end(), data, data + count * db->dim() * sizeof(float));
    bytes.insert(bytes.end(), frames.begin(), frames.end());
    put_pod(bytes, epzero::crc32c(bytes.data(), bytes.size()));
    // A leftover temp file was never published and cannot have changed either WAL.
    if (fs::is_regular_file(tmp)) fs::remove(tmp);
    const int fd = sys::open(tmp, O_CREAT | O_EXCL | O_WRONLY);
    if (fd < 0) fail_errno("create c_batch.tmp");
    try {
      write_all(fd, bytes.data(), bytes.size());
      sync_fd(fd);
    } catch (...) {
      sys::close(fd);
      throw;
    }
    if (sys::close(fd) != 0) fail_errno("close c_batch.tmp");
    fs::rename(tmp, pending);
    recovery_required = true;
    sync_dir(dir);
  }

  void finish_batch() {
    db->flush();
    sync_fd(docs_wal_fd);
    sync_dir(dir);
    if (!fs::remove(dir / "c_batch.redo")) throw std::runtime_error("missing batch redo file");
    sync_dir(dir);
    recovery_required = false;
  }

  void recover_batch() {
    const auto path = dir / "c_batch.redo";
    if (!fs::exists(path)) return;
    const auto size = fs::file_size(path);
    if (size < 20 || size > SIZE_MAX) throw std::runtime_error("invalid c_batch.redo size");
    const int fd = sys::open(path, O_RDONLY);
    if (fd < 0) fail_errno("open c_batch.redo");
    std::vector<std::uint8_t> bytes;
    try {
      bytes = read_all_fd(fd, static_cast<std::size_t>(size));
    } catch (...) {
      sys::close(fd);
      throw;
    }
    sys::close(fd);
    if (bytes.size() != size) throw std::runtime_error("short read of c_batch.redo");
    const std::size_t end = bytes.size() - 4;
    std::size_t pos = 0;
    std::uint32_t magic, dim, crc;
    std::uint64_t count;
    std::memcpy(&crc, bytes.data() + end, 4);
    if (epzero::crc32c(bytes.data(), end) != crc ||
        !get_pod(bytes.data(), end, pos, magic) || magic != 0x31425045 ||
        !get_pod(bytes.data(), end, pos, dim) || dim != db->dim() || dim == 0 ||
        !get_pod(bytes.data(), end, pos, count) || !count ||
        count > (end - pos) / (sizeof(float) * std::uint64_t{dim} + 25)) {
      throw std::runtime_error("corrupt or incompatible c_batch.redo");
    }
    std::vector<float> vectors(static_cast<std::size_t>(count) * dim);
    std::memcpy(vectors.data(), bytes.data() + pos, vectors.size() * sizeof(float));
    pos += vectors.size() * sizeof(float);
    for (float v : vectors) {
      if (!std::isfinite(v)) throw std::runtime_error("invalid batch vector");
    }
    const auto start = pos;
    std::vector<std::uint64_t> labels(static_cast<std::size_t>(count));
    for (auto& label : labels) {
      std::uint32_t len, frame_crc, text, meta;
      std::uint8_t op;
      if (!get_pod(bytes.data(), end, pos, len) || !get_pod(bytes.data(), end, pos, frame_crc) ||
          len < 17 || len > end - pos || epzero::crc32c(bytes.data() + pos, len) != frame_crc ||
          !get_pod(bytes.data(), end, pos, op) || op != kDocOpUpsert ||
          !get_pod(bytes.data(), end, pos, label) || !get_pod(bytes.data(), end, pos, text) ||
          !get_pod(bytes.data(), end, pos, meta) || 17ull + text + meta != len) {
        throw std::runtime_error("invalid batch document frame");
      }
      const auto* str = reinterpret_cast<const char*>(bytes.data() + pos);
      docs[label] = DocEntry{std::string(str, text), std::string(str + text, meta)};
      pos += len - 17;
    }
    if (pos != end) throw std::runtime_error("trailing batch data");
    for (std::size_t i = 0; i < labels.size(); ++i) {
      db->upsert(labels[i], vectors.data() + i * dim);
    }
    append_docs_wal_locked(std::vector<std::uint8_t>(bytes.begin() + start, bytes.begin() + end));
    docs_wal_ops += labels.size() - 1;
    finish_batch();
  }

  ~epzero_store() {
    if (docs_wal_fd >= 0) sys::close(docs_wal_fd);
  }

  void load_docs_snapshot() {
    const fs::path snap_path = dir / "c_docs.snap";
    if (!fs::exists(snap_path)) return;
    const int fd = sys::open(snap_path, O_RDONLY);
    if (fd < 0) fail_errno("open c_docs.snap");
    std::vector<std::uint8_t> bytes;
    try {
      const auto fsize = static_cast<std::size_t>(fs::file_size(snap_path));
      bytes = read_all_fd(fd, fsize);
    } catch (...) {
      sys::close(fd);
      throw;
    }
    sys::close(fd);

    if (bytes.size() < 8 + 4 + 8 + 4) throw std::runtime_error("corrupt c_docs.snap: truncated header");
    if (std::memcmp(bytes.data(), kDocsSnapMagic, 8) != 0) throw std::runtime_error("corrupt c_docs.snap: bad magic");
    const std::size_t body_len = bytes.size() - 4;
    std::uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, bytes.data() + body_len, 4);
    if (epzero::crc32c(bytes.data(), body_len) != expected_crc) {
      throw std::runtime_error("corrupt c_docs.snap: CRC32C mismatch");
    }

    std::size_t pos = 8;
    std::uint32_t flags = 0;
    std::uint64_t count = 0;
    if (!get_pod(bytes.data(), body_len, pos, flags) || !get_pod(bytes.data(), body_len, pos, count)) {
      throw std::runtime_error("corrupt c_docs.snap: invalid header");
    }
    (void)flags;

    std::unordered_map<std::uint64_t, DocEntry> loaded;
    loaded.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(count, 1'000'000)));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint64_t label = 0;
      std::uint32_t text_len = 0;
      std::uint32_t meta_len = 0;
      if (!get_pod(bytes.data(), body_len, pos, label) ||
          !get_pod(bytes.data(), body_len, pos, text_len) ||
          !get_pod(bytes.data(), body_len, pos, meta_len)) {
        throw std::runtime_error("corrupt c_docs.snap: truncated record header");
      }
      if (pos + text_len + meta_len > body_len) {
        throw std::runtime_error("corrupt c_docs.snap: truncated record payload");
      }
      DocEntry entry;
      entry.text.assign(reinterpret_cast<const char*>(bytes.data() + pos), text_len);
      pos += text_len;
      entry.metadata_json.assign(reinterpret_cast<const char*>(bytes.data() + pos), meta_len);
      pos += meta_len;
      loaded[label] = std::move(entry);
    }
    if (pos != body_len) throw std::runtime_error("corrupt c_docs.snap: trailing bytes");
    docs = std::move(loaded);
  }

  void open_and_replay_docs_wal() {
    const fs::path wal_path = dir / "c_docs.wal";
    docs_wal_fd = sys::open(wal_path, O_RDWR | O_CREAT);
    if (docs_wal_fd < 0) fail_errno("open c_docs.wal");
    const auto fsize = static_cast<std::size_t>(fs::file_size(wal_path));
    const auto bytes = read_all_fd(docs_wal_fd, fsize);

    std::size_t pos = 0;
    std::size_t ops = 0;
    while (pos + 8 <= bytes.size()) {
      std::uint32_t length = 0;
      std::uint32_t crc = 0;
      std::memcpy(&length, bytes.data() + pos, 4);
      std::memcpy(&crc, bytes.data() + pos + 4, 4);
      if (length < 9 || pos + 8 + length > bytes.size()) break;
      const std::uint8_t* payload = bytes.data() + pos + 8;
      if (epzero::crc32c(payload, length) != crc) break;

      const std::uint8_t op = payload[0];
      std::uint64_t label = 0;
      std::memcpy(&label, payload + 1, 8);
      if (op == kDocOpUpsert) {
        if (length < 1 + 8 + 4 + 4) break;
        std::uint32_t text_len = 0;
        std::uint32_t meta_len = 0;
        std::memcpy(&text_len, payload + 9, 4);
        std::memcpy(&meta_len, payload + 13, 4);
        if (static_cast<std::size_t>(1 + 8 + 4 + 4) + text_len + meta_len != length) break;
        DocEntry entry;
        entry.text.assign(reinterpret_cast<const char*>(payload + 17), text_len);
        entry.metadata_json.assign(reinterpret_cast<const char*>(payload + 17 + text_len), meta_len);
        docs[label] = std::move(entry);
      } else if (op == kDocOpRemove) {
        if (length != 9) break;
        docs.erase(label);
      } else {
        break;
      }
      pos += 8 + length;
      ++ops;
    }

    // Truncate torn/corrupt tail so future appends land cleanly after the last good record.
    if (pos < bytes.size()) {
      if (sys::truncate(docs_wal_fd, static_cast<sys::offset_t>(pos)) != 0) fail_errno("truncate c_docs.wal");
      sync_fd(docs_wal_fd);
    }
    if (sys::seek(docs_wal_fd, static_cast<sys::offset_t>(pos)) < 0) fail_errno("seek c_docs.wal");
    docs_wal_bytes = pos;
    docs_wal_ops = ops;
  }

  void reconcile_with_db_and_rebuild_text() {
    for (auto it = docs.begin(); it != docs.end();) {
      if (!db->contains(it->first)) {
        it = docs.erase(it);
      } else {
        ++it;
      }
    }
    if (enable_text) {
      text = std::make_unique<epzero::TextIndex>();
      for (const auto& [label, entry] : docs) {
        if (!entry.text.empty()) text->add(label, entry.text);
      }
    }
  }

  void append_docs_wal_locked(const std::vector<std::uint8_t>& frame_bytes) {
    write_all(docs_wal_fd, frame_bytes.data(), frame_bytes.size());
    docs_wal_bytes += frame_bytes.size();
    ++docs_wal_ops;
    if (sync_mode == epzero::SyncMode::Always) {
      sync_fd(docs_wal_fd);
    }
  }

  // Caller holds write_mu.
  void checkpoint_docs_locked() {
    std::vector<std::uint8_t> buf;
    {
      std::shared_lock dlock(doc_mu);
      buf.reserve(32 + docs.size() * 64);
      buf.insert(buf.end(), reinterpret_cast<const std::uint8_t*>(kDocsSnapMagic),
                 reinterpret_cast<const std::uint8_t*>(kDocsSnapMagic) + 8);
      const std::uint32_t flags = enable_text ? 1u : 0u;
      put_pod(buf, flags);
      put_pod(buf, static_cast<std::uint64_t>(docs.size()));
      for (const auto& [label, entry] : docs) {
        put_pod(buf, label);
        put_pod(buf, static_cast<std::uint32_t>(entry.text.size()));
        put_pod(buf, static_cast<std::uint32_t>(entry.metadata_json.size()));
        if (!entry.text.empty()) {
          const auto* p = reinterpret_cast<const std::uint8_t*>(entry.text.data());
          buf.insert(buf.end(), p, p + entry.text.size());
        }
        if (!entry.metadata_json.empty()) {
          const auto* p = reinterpret_cast<const std::uint8_t*>(entry.metadata_json.data());
          buf.insert(buf.end(), p, p + entry.metadata_json.size());
        }
      }
    }
    const std::uint32_t crc = epzero::crc32c(buf.data(), buf.size());
    put_pod(buf, crc);

    const fs::path snap_path = dir / "c_docs.snap";
    const fs::path tmp_path = dir / "c_docs.snap.tmp";
    const int fd = sys::open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) fail_errno("open c_docs.snap.tmp");
    try {
      write_all(fd, buf.data(), buf.size());
      sync_fd(fd);
    } catch (...) {
      sys::close(fd);
      throw;
    }
    sys::close(fd);
    fs::rename(tmp_path, snap_path);
    sync_dir(dir);

    if (sys::truncate(docs_wal_fd, 0) != 0) fail_errno("truncate c_docs.wal");
    if (sys::seek(docs_wal_fd, 0) < 0) fail_errno("seek c_docs.wal");
    sync_fd(docs_wal_fd);
    docs_wal_bytes = 0;
    docs_wal_ops = 0;
  }

  void maybe_checkpoint_docs_locked() {
    if (docs_wal_bytes >= kDocsWalCheckpointBytes || docs_wal_ops >= kDocsWalCheckpointOps) {
      checkpoint_docs_locked();
    }
  }
};

extern "C" {

EPZERO_API const char* epzero_last_error(void) { return g_last_error.c_str(); }

EPZERO_API const char* epzero_version(void) { return EPZERO_VERSION_STR; }

EPZERO_API uint32_t epzero_c_api_version(void) { return EPZERO_C_API_VERSION; }

EPZERO_API void epzero_string_free(char* s) { std::free(s); }

/* =========================================================================
 * Standalone Index Handle
 * ========================================================================= */

EPZERO_API epzero_index_t* epzero_index_create(uint32_t dim,
                                               int      metric,
                                               size_t   max_elements,
                                               uint32_t m,
                                               uint32_t ef_construction) {
  clear_error();
  try {
    if (dim == 0) {
      set_error("dim must be greater than 0");
      return nullptr;
    }
    if (max_elements == 0) {
      set_error("max_elements must be greater than 0");
      return nullptr;
    }
    epzero::Metric parsed_metric = epzero::Metric::L2;
    if (!parse_metric(metric, parsed_metric)) return nullptr;

    epzero::HnswParams params;
    params.dim = dim;
    params.metric = parsed_metric;
    params.max_elements = max_elements;
    params.M = (m == 0) ? 16 : m;
    params.ef_construction = (ef_construction == 0) ? 200 : ef_construction;

    auto handle = std::make_unique<epzero_index>();
    handle->index = std::make_unique<epzero::HnswIndex>(params);
    return handle.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API epzero_index_t* epzero_index_load(const char* path) {
  clear_error();
  try {
    if (!path || path[0] == '\0') {
      set_error("path must not be null or empty");
      return nullptr;
    }
    auto handle = std::make_unique<epzero_index>();
    handle->index = epzero::HnswIndex::load(path);
    return handle.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API int epzero_index_save(epzero_index_t* idx, const char* path) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!path || path[0] == '\0') {
      set_error("path must not be null or empty");
      return EPZERO_ERR_INVALID_ARG;
    }
    idx->index->save(path);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_index_add(epzero_index_t* idx,
                                uint64_t        label,
                                const float*    vector,
                                uint32_t        dim) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!vector) {
      set_error("vector must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != idx->index->params().dim) {
      set_error("vector dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    idx->index->add(label, vector);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_index_remove(epzero_index_t* idx, uint64_t label) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    (void)idx->index->remove(label);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_index_search(epzero_index_t* idx,
                                   const float*    query,
                                   uint32_t        dim,
                                   size_t          k,
                                   uint32_t        ef,
                                   uint64_t*       out_labels,
                                   float*          out_distances,
                                   size_t*         out_count) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!query || !out_count) {
      set_error("query and out_count must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != idx->index->params().dim) {
      set_error("query dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (k == 0) {
      *out_count = 0;
      return EPZERO_OK;
    }
    if (!out_labels || !out_distances) {
      set_error("out_labels and out_distances must not be null when k > 0");
      return EPZERO_ERR_INVALID_ARG;
    }
    epzero::SearchOptions opts;
    opts.ef = (ef == 0) ? std::max<std::size_t>(k, 64) : static_cast<std::size_t>(ef);
    *out_count = idx->index->search_into(query, k, out_labels, out_distances, opts);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API size_t epzero_index_size(epzero_index_t* idx) {
  clear_error();
  if (!idx || !idx->index) {
    set_error("index handle must not be null");
    return 0;
  }
  return idx->index->live_count();
}

EPZERO_API char* epzero_index_in_degree_stats_json(epzero_index_t* idx) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return nullptr;
    }
    return dup_cstr(format_indeg_json(idx->index->in_degree_stats()));
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API int epzero_index_repair_tail(epzero_index_t* idx,
                                        size_t          budget,
                                        uint32_t        ef,
                                        size_t*         out_repaired) {
  clear_error();
  try {
    if (!idx || !idx->index) {
      set_error("index handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    epzero::RepairTailOptions opts;
    opts.budget_nodes = budget;
    if (ef != 0) opts.ef_repair = ef;
    const auto res = idx->index->repair_tail(opts);
    if (out_repaired) *out_repaired = res.targets_repaired;
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API void epzero_index_free(epzero_index_t* idx) { delete idx; }

/* =========================================================================
 * Unified Durable Hybrid Store Handle
 * ========================================================================= */

EPZERO_API epzero_store_t* epzero_store_open(const char* dir,
                                             uint32_t    dim,
                                             int         metric,
                                             size_t      max_elements,
                                             uint32_t    m,
                                             uint32_t    ef_construction,
                                             int         sync_mode,
                                             int         enable_text) {
  clear_error();
  try {
    if (!dir || dir[0] == '\0') {
      set_error("dir must not be null or empty");
      return nullptr;
    }
    if (dim == 0) {
      set_error("dim must be greater than 0");
      return nullptr;
    }
    epzero::Metric parsed_metric = epzero::Metric::L2;
    if (!parse_metric(metric, parsed_metric)) return nullptr;
    epzero::SyncMode parsed_sync = epzero::SyncMode::Always;
    if (!parse_sync_mode(sync_mode, parsed_sync)) return nullptr;

    epzero::HnswParams params;
    params.dim = dim;
    params.metric = parsed_metric;
    params.max_elements = (max_elements == 0) ? 1024 : max_elements;
    params.M = (m == 0) ? 16 : m;
    params.ef_construction = (ef_construction == 0) ? 200 : ef_construction;

    epzero::DatabaseOptions db_opts;
    db_opts.sync = parsed_sync;
    db_opts.auto_grow = true;

    auto store = std::make_unique<epzero_store>();
    store->dir = utf8_path(dir);
    store->sync_mode = parsed_sync;
    store->enable_text = (enable_text != 0);

    fs::create_directories(store->dir);
    store->db = epzero::Database::open(dir, params, db_opts);
    if (store->db->dim() != dim) {
      set_error("opened store dimension (" + std::to_string(store->db->dim()) +
                ") does not match requested dim (" + std::to_string(dim) + ")");
      return nullptr;
    }
    store->load_docs_snapshot();
    store->open_and_replay_docs_wal();
    store->recover_batch();
    store->reconcile_with_db_and_rebuild_text();
    return store.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API int epzero_store_upsert(epzero_store_t* store,
                                   uint64_t        label,
                                   const float*    vector,
                                   uint32_t        dim,
                                   const char*     text_utf8,
                                   const char*     metadata_json_utf8) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!vector) {
      set_error("vector must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != store->db->dim()) {
      set_error("vector dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < dim; ++i) {
      if (!std::isfinite(vector[i])) {
        set_error("vector contains NaN or infinity");
        return EPZERO_ERR_INVALID_ARG;
      }
    }

    const std::string_view text_sv = text_utf8 ? std::string_view(text_utf8) : std::string_view{};
    const std::string_view meta_sv = metadata_json_utf8 ? std::string_view(metadata_json_utf8) : std::string_view{};

    std::lock_guard wlock(store->write_mu);
    store->check_ready();

    // Log doc sidecar first, then commit vector WAL + HNSW. On crash between the two,
    // reopen reconciles docs against db->contains(label), preventing orphaned doc rows.
    std::vector<std::uint8_t> frame_bytes;
    encode_doc_upsert_frame(frame_bytes, label, text_sv, meta_sv);
    store->append_docs_wal_locked(frame_bytes);

    store->db->upsert(label, vector);

    {
      std::unique_lock dlock(store->doc_mu);
      store->docs[label] = DocEntry{std::string(text_sv), std::string(meta_sv)};
      if (store->enable_text && store->text) {
        if (text_sv.empty()) {
          store->text->remove(label);
        } else {
          store->text->add(label, text_sv);
        }
      }
    }
    store->maybe_checkpoint_docs_locked();
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_upsert_batch(epzero_store_t*    store,
                                         size_t             count,
                                         const uint64_t*    labels,
                                         const float*       vectors,
                                         uint32_t           dim,
                                         const char* const* texts_utf8,
                                         const char* const* metadatas_json_utf8) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (count == 0) return EPZERO_OK;
    if (!labels || !vectors) {
      set_error("labels and vectors must not be null when count > 0");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != store->db->dim()) {
      set_error("vector dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }

    std::lock_guard wlock(store->write_mu);
    store->check_ready();
    if (count > SIZE_MAX / 64 || count > SIZE_MAX / sizeof(float) / dim) {
      set_error("batch size overflow");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::vector<std::uint8_t> batch_frames;
    batch_frames.reserve(count * 64);

    for (std::size_t i = 0; i < count; ++i) {
      const float* vec = vectors + i * static_cast<std::size_t>(dim);
      for (uint32_t d = 0; d < dim; ++d) {
        if (!std::isfinite(vec[d])) {
          set_error("vector contains NaN or Inf");
          return EPZERO_ERR_INVALID_ARG;
        }
      }
      const std::string_view text_sv = (texts_utf8 && texts_utf8[i]) ? std::string_view(texts_utf8[i]) : std::string_view();
      const std::string_view meta_sv =
          (metadatas_json_utf8 && metadatas_json_utf8[i]) ? std::string_view(metadatas_json_utf8[i]) : std::string_view();
      encode_doc_upsert_frame(batch_frames, labels[i], text_sv, meta_sv);
    }

    std::unique_lock batch_lock(store->batch_mu);
    store->stage_batch(batch_frames, vectors, count);
    // Deduplicate labels (last-write-wins) so Database::upsert_batch logs and fsyncs the entire
    // batch in a single WAL write instead of N sequential fsyncs.
    std::unordered_map<uint64_t, std::size_t> last_index;
    last_index.reserve(count);
    for (std::size_t i = 0; i < count; ++i) last_index[labels[i]] = i;
    if (last_index.size() == count) {
      (void)store->db->upsert_batch(labels, vectors, count);
    } else {
      std::vector<uint64_t> dedup_labels;
      std::vector<float> dedup_vectors;
      dedup_labels.reserve(last_index.size());
      dedup_vectors.reserve(last_index.size() * static_cast<std::size_t>(dim));
      for (std::size_t i = 0; i < count; ++i) {
        if (last_index[labels[i]] != i) continue;
        dedup_labels.push_back(labels[i]);
        const float* vec = vectors + i * static_cast<std::size_t>(dim);
        dedup_vectors.insert(dedup_vectors.end(), vec, vec + dim);
      }
      (void)store->db->upsert_batch(dedup_labels.data(), dedup_vectors.data(), dedup_labels.size());
    }
    store->append_docs_wal_locked(batch_frames);
    {
      std::unique_lock dlock(store->doc_mu);
      for (std::size_t i = 0; i < count; ++i) {
        const std::string_view text_sv = (texts_utf8 && texts_utf8[i]) ? std::string_view(texts_utf8[i]) : std::string_view();
        const std::string_view meta_sv =
            (metadatas_json_utf8 && metadatas_json_utf8[i]) ? std::string_view(metadatas_json_utf8[i]) : std::string_view();
        store->docs[labels[i]] = DocEntry{std::string(text_sv), std::string(meta_sv)};
        if (store->enable_text && store->text) {
          if (text_sv.empty()) {
            store->text->remove(labels[i]);
          } else {
            store->text->add(labels[i], text_sv);
          }
        }
      }
    }
    store->docs_wal_ops += (count > 0 ? count - 1 : 0);
    store->finish_batch();
    store->maybe_checkpoint_docs_locked();
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_remove(epzero_store_t* store, uint64_t label) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::lock_guard wlock(store->write_mu);
    store->check_ready();
    const auto removed_vec = store->db->remove(label);
    bool removed_doc = false;
    {
      std::unique_lock dlock(store->doc_mu);
      removed_doc = store->docs.erase(label) > 0;
      if (store->enable_text && store->text) {
        (void)store->text->remove(label);
      }
    }
    if (removed_vec.has_value() || removed_doc) {
      std::vector<std::uint8_t> frame_bytes;
      encode_doc_remove_frame(frame_bytes, label);
      store->append_docs_wal_locked(frame_bytes);
      store->maybe_checkpoint_docs_locked();
    }
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_search_dense(epzero_store_t* store,
                                         const float*    query,
                                         uint32_t        dim,
                                         size_t          k,
                                         uint32_t        ef,
                                         uint64_t*       out_labels,
                                         float*          out_scores,
                                         size_t*         out_count) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    if (!query || !out_count) {
      set_error("query and out_count must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != store->db->dim()) {
      set_error("query dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (k == 0) {
      *out_count = 0;
      return EPZERO_OK;
    }
    if (!out_labels || !out_scores) {
      set_error("out_labels and out_scores must not be null when k > 0");
      return EPZERO_ERR_INVALID_ARG;
    }
    epzero::SearchOptions opts;
    opts.ef = (ef == 0) ? std::max<std::size_t>(k, 64) : static_cast<std::size_t>(ef);
    *out_count = store->db->search_into(query, k, out_labels, out_scores, opts);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_search_hybrid(epzero_store_t* store,
                                          const float*    query,
                                          uint32_t        dim,
                                          const char*     query_text_utf8,
                                          size_t          k,
                                          uint32_t        ef,
                                          double          vec_weight,
                                          double          text_weight,
                                          double          rrf_k,
                                          uint64_t*       out_labels,
                                          float*          out_scores,
                                          size_t*         out_count) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    if (!out_count) {
      set_error("out_count must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    const bool has_vec = (query != nullptr);
    const std::string_view qtext = query_text_utf8 ? std::string_view(query_text_utf8) : std::string_view{};
    const bool has_text = !qtext.empty() && store->enable_text && store->text != nullptr;

    if (has_vec && dim != store->db->dim()) {
      set_error("query dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!has_vec && qtext.empty()) {
      set_error("at least one of query vector or query_text_utf8 must be provided");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (k == 0) {
      *out_count = 0;
      return EPZERO_OK;
    }
    if (!out_labels || !out_scores) {
      set_error("out_labels and out_scores must not be null when k > 0");
      return EPZERO_ERR_INVALID_ARG;
    }

    const double eff_rrf_k = (rrf_k > 0.0 && std::isfinite(rrf_k)) ? rrf_k : 60.0;
    const double eff_vec_w = (vec_weight >= 0.0 && std::isfinite(vec_weight)) ? vec_weight : 1.0;
    const double eff_txt_w = (text_weight >= 0.0 && std::isfinite(text_weight)) ? text_weight : 1.0;
    const std::size_t cand_k = std::max<std::size_t>(k * 4, 50);

    std::vector<std::vector<epzero::SearchResult>> lists;
    std::vector<double> weights;

    if (has_vec && eff_vec_w > 0.0) {
      epzero::SearchOptions opts;
      opts.ef = std::max<std::size_t>(ef == 0 ? 64 : static_cast<std::size_t>(ef), cand_k);
      lists.push_back(store->db->search(query, cand_k, opts));
      weights.push_back(eff_vec_w);
    }
    if (has_text && eff_txt_w > 0.0) {
      std::shared_lock dlock(store->doc_mu);
      lists.push_back(store->text->search(qtext, cand_k));
      weights.push_back(eff_txt_w);
    }

    if (lists.empty()) {
      *out_count = 0;
      return EPZERO_OK;
    }

    const auto fused = epzero::fuse_rankings(lists, k, eff_rrf_k, weights);
    const std::size_t n = std::min(k, fused.size());
    for (std::size_t i = 0; i < n; ++i) {
      out_labels[i] = fused[i].label;
      out_scores[i] = -fused[i].distance;  // positive RRF score (higher is better)
    }
    *out_count = n;
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_get_vector(epzero_store_t* store,
                                       uint64_t        label,
                                       float*          out_vector,
                                       uint32_t        dim) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    if (!out_vector) {
      set_error("out_vector must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (dim != store->db->dim()) {
      set_error("out_vector dimension mismatch");
      return EPZERO_ERR_INVALID_ARG;
    }
    if (!store->db->get_vector(label, out_vector)) {
      set_error("label not found");
      return EPZERO_ERR_NOT_FOUND;
    }
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API char* epzero_store_get_metadata_json(epzero_store_t* store, uint64_t label) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return nullptr;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    std::shared_lock dlock(store->doc_mu);
    const auto it = store->docs.find(label);
    if (it == store->docs.end()) {
      set_error("label not found");
      return nullptr;
    }
    return dup_cstr(it->second.metadata_json);
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API int epzero_store_live_labels(epzero_store_t* store,
                                        uint64_t*       out_labels,
                                        size_t          capacity,
                                        size_t*         out_count) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    if (!out_count) {
      set_error("out_count must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    const auto labels = store->db->live_labels();
    *out_count = labels.size();
    if (out_labels && capacity > 0) {
      const std::size_t n = std::min(capacity, labels.size());
      std::memcpy(out_labels, labels.data(), n * sizeof(uint64_t));
    }
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API size_t epzero_store_count(epzero_store_t* store) {
  clear_error();
  if (!store || !store->db) {
    set_error("store handle must not be null");
    return 0;
  }
  try {
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    return store->db->size();
  } catch (const std::exception& e) {
    set_error(e.what());
    return 0;
  }
}

EPZERO_API int epzero_store_flush(epzero_store_t* store) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::lock_guard wlock(store->write_mu);
    store->check_ready();
    store->db->flush();
    if (store->docs_wal_fd >= 0) sync_fd(store->docs_wal_fd);
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API int epzero_store_compact(epzero_store_t* store) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return EPZERO_ERR_INVALID_ARG;
    }
    std::lock_guard wlock(store->write_mu);
    store->check_ready();
    (void)store->db->compact();
    store->db->checkpoint();
    store->checkpoint_docs_locked();
    if (store->enable_text && store->text) {
      auto compacted = store->text->compacted();
      std::unique_lock dlock(store->doc_mu);
      *store->text = std::move(compacted);
    }
    return EPZERO_OK;
  } catch (const std::exception& e) {
    return map_exception(e);
  } catch (...) {
    set_error("unknown internal error");
    return EPZERO_ERR_INTERNAL;
  }
}

EPZERO_API char* epzero_store_health_json(epzero_store_t* store) {
  clear_error();
  try {
    if (!store || !store->db) {
      set_error("store handle must not be null");
      return nullptr;
    }
    std::shared_lock batch_lock(store->batch_mu);
    store->check_ready();
    const auto h = store->db->health();
    const auto indeg = store->db->in_degree_stats();
    std::size_t text_docs = 0;
    if (store->enable_text && store->text) {
      std::shared_lock dlock(store->doc_mu);
      text_docs = store->text->size();
    }

    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(9);
    os << '{'
       << "\"live\":" << h.live << ','
       << "\"deleted\":" << h.deleted << ','
       << "\"growth\":" << safe_json_double(h.growth) << ','
       << "\"nav_variance_built\":" << safe_json_double(h.nav_variance_built) << ','
       << "\"nav_variance_now\":" << safe_json_double(h.nav_variance_now) << ','
       << "\"code_error\":" << safe_json_double(h.code_error) << ','
       << "\"low_indeg_frac\":" << safe_json_double(h.low_indeg_frac) << ','
       << "\"tail_indeg_ratio\":" << safe_json_double(h.tail_indeg_ratio) << ','
       << "\"last_lsn\":" << store->db->last_lsn() << ','
       << "\"enable_text\":" << (store->enable_text ? "true" : "false") << ','
       << "\"text_documents\":" << text_docs << ','
       << "\"in_degree\":" << format_indeg_json(indeg) << ','
       << "\"advice\":[";
    for (std::size_t i = 0; i < h.advice.size(); ++i) {
      if (i > 0) os << ',';
      os << '"' << json_escape(h.advice[i]) << '"';
    }
    os << "]}";
    return dup_cstr(os.str());
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown internal error");
    return nullptr;
  }
}

EPZERO_API void epzero_store_close(epzero_store_t* store) { delete store; }

}  // extern "C"
