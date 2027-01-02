#include "epzero/hnsw.h"

#include <algorithm>
#include <charconv>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <sys/mman.h>
#endif

#include "epzero/parallel.h"
#include "platform.h"
#include "pca.h"
#include "sq4.h"
#include "rabitq.h"
#include "visited_pool.h"

namespace epzero {
namespace {

constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'H', 'N', 'S', 'W'};
// Written before the project was renamed from Oryx; still loaded.
constexpr char kLegacyMagic[8] = {'O', 'R', 'Y', 'X', 'H', 'N', 'S', 'W'};
// v2: quantization + tombstones. v3: nav_dim and its directions. v4 (0.4.0): v3 plus the IndexProfile.
// v5: v4 plus a storage-flags byte (16-bit vectors) and the profile's calibration size and variance held.
// Each newer version is written only by indexes that need it, so others stay readable by older builds,
// and every older version stays readable (docs/file-format.md).
constexpr std::uint32_t kFormatVersion = 2;
constexpr std::uint32_t kFormatVersionNav = 3;
constexpr std::uint32_t kFormatVersionProfile = 4;  // read only: written by 0.4
constexpr std::uint32_t kFormatVersionFlags = 5;
constexpr std::size_t kMaxProfileString = 4096;
constexpr std::size_t kRerankBlock = 16;
constexpr int kMaxLevel = 31;

bool is_default(const IndexProfile& p) noexcept {
  const IndexProfile d;
  return p.k == d.k && p.ef == d.ef && p.rerank == d.rerank && p.rerank_z == d.rerank_z && p.recall_target == 0.0f &&
         p.calibrated_size == 0 && p.nav_variance == 0.0f &&
         !p.built_on_codes && !p.refined && !p.filled && p.prefetch_depth == d.prefetch_depth && p.prefetch_lines == d.prefetch_lines &&
         p.machine.empty() && p.notes.empty();
}

std::size_t round_up(std::size_t value, std::size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

inline void prefetch(const void* p) noexcept { platform::prefetch(p); }

// The first `lines` cache lines at `p`.
inline void prefetch_lines(const void* p, std::size_t lines) noexcept {
  const auto* bytes = static_cast<const std::byte*>(p);
  for (std::size_t i = 0; i < lines; ++i) prefetch(bytes + 64 * i);
}

// Neighbor lists are read without any lock while writers (serialized per node by node_locks_)
// update them, so every slot is accessed atomically. Writers publish with release stores and
// readers use acquire loads: a reader that observes a node id is guaranteed to also observe
// that node's vector and label, which were written before the id was first published. On
// x86-64 both compile to plain MOVs; on AArch64 to LDAR/STLR. (The GCC/Clang atomic builtins,
// rather than std::atomic_ref: Apple's standard library doesn't have atomic_ref yet.)
inline std::uint32_t load_link(const std::uint32_t& slot) noexcept { return platform::load_acquire(slot); }

inline void store_link(std::uint32_t& slot, std::uint32_t value) noexcept {
  platform::store_release(slot, value);
}

// Large blocks are backed by 2 MiB transparent huge pages: search touches nodes at random, and
// with 4 KiB pages nearly every node visit would also be a TLB miss. Measured on SIFT1M:
// +10-15% QPS and -16% p99 latency. The block is zeroed (every neighbor count starts at 0).
// EPZERO_NO_HUGEPAGES=1 turns the request off, so benchmarks can compare libraries on equal pages
// (on a kernel where huge pages are opt-in, only a library that asks for them gets them).
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
bool huge_pages_wanted() {
  static const bool wanted = [] {
    const char* off = std::getenv("EPZERO_NO_HUGEPAGES");
    return off == nullptr || off[0] == '\0' || std::string_view(off) == "0";
  }();
  return wanted;
}
#endif

void* allocate_block(std::size_t bytes) {
  constexpr std::size_t kHugePage = std::size_t{2} << 20;
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
  const bool huge = bytes >= kHugePage && huge_pages_wanted();
#else
  const bool huge = false;  // no transparent huge pages to ask for; 2 MiB alignment would only waste memory
#endif
  bytes = round_up(std::max<std::size_t>(bytes, 64), huge ? kHugePage : 64);
  void* block = platform::aligned_alloc(huge ? kHugePage : 64, bytes);
  if (block == nullptr) throw std::bad_alloc();
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
  if (huge) madvise(block, bytes, MADV_HUGEPAGE);  // advisory; ignored if THP is disabled
#endif
  // Zeroed on every core, in huge-page-sized pieces. The first write places a page on the memory of
  // the core that makes it, so zeroing on one thread put a whole index on one NUMA node of a
  // many-socket server, where every build and search thread then shared that node's bandwidth.
  constexpr std::size_t kPiece = std::size_t{2} << 20;
  if (bytes >= 32 * kPiece) {
    auto* bytes_at = static_cast<std::byte*>(block);
    parallel_for(0, (bytes + kPiece - 1) / kPiece, 0, [&](std::size_t piece) {
      const std::size_t start = piece * kPiece;
      std::memset(bytes_at + start, 0, std::min(kPiece, bytes - start));
    });
  } else {
    std::memset(block, 0, bytes);
  }
  return block;
}

// The beam of a layer search: the best `capacity` nodes found so far, sorted by distance, each
// marked once expanded, with a cursor at the closest one not yet expanded. It replaces a pair of
// binary heaps (candidates to expand, and the best found): one sorted array, mostly in L1, where
// an insert is a binary search and a short memmove and taking the next node is a cursor step,
// instead of two heaps whose pushes and pops branch unpredictably at every level (measured: a
// heap's pop alone was 13% of GloVe-100 search time). It also tells for free where a node
// landed, which is what patience needs ("did the best k change?").
class Beam {
 public:
  static constexpr std::size_t kRejected = std::numeric_limits<std::size_t>::max();
  static constexpr std::uint32_t kExpandedBit = 0x80000000u;
  static constexpr std::uint32_t kIdMask = 0x7fffffffu;
  static constexpr std::size_t kInlineCap = 256;

  // 8 bytes per item (expanded packed in bit 31 of id): 8 items per cache line and 33% smaller memmove.
  struct Item {
    float distance;
    std::uint32_t tagged_id;
    std::uint32_t id() const noexcept { return tagged_id & kIdMask; }
    bool expanded() const noexcept { return (tagged_id & kExpandedBit) != 0; }
    void mark_expanded() noexcept { tagged_id |= kExpandedBit; }
  };

  explicit Beam(std::size_t capacity) : capacity_(std::max<std::size_t>(capacity, 1)) {
    if (capacity_ + 1 <= kInlineCap) {
      data_ = inline_items_;
    } else {
      heap_items_.resize(capacity_ + 1);
      data_ = heap_items_.data();
    }
  }

  bool full() const noexcept { return size_ == capacity_; }
  std::size_t size() const noexcept { return size_; }
  const Item& operator[](std::size_t i) const noexcept { return data_[i]; }
  // Distances at least this far can't enter (infinite while there is room).
  float bound() const noexcept { return full() ? data_[size_ - 1].distance : std::numeric_limits<float>::infinity(); }

  // Inserts `id` unless the beam is full and `distance` is no better than its worst; returns the
  // position it took, or kRejected. Equal distances keep the earlier-found node first.
  std::size_t insert(float distance, std::uint32_t id) noexcept {
    if (full() && distance >= data_[size_ - 1].distance) return kRejected;
    // Branchless upper_bound: compiles to cmov, avoiding unpredictable branch mispredictions on every beam insert.
    std::size_t lo = 0;
    std::size_t len = size_;
    while (len > 1) {
      const std::size_t half = len >> 1;
      lo += (data_[lo + half].distance <= distance) ? half : 0;
      len -= half;
    }
    if (len == 1 && data_[lo].distance <= distance) ++lo;
    std::memmove(&data_[lo + 1], &data_[lo], (size_ - lo) * sizeof(Item));  // the last falls off when full
    data_[lo] = {distance, id};
    if (size_ < capacity_) ++size_;
    if (lo < cursor_) cursor_ = lo;
    return lo;
  }

  bool has_next() const noexcept { return cursor_ < size_; }
  std::uint32_t peek_next() const noexcept { return data_[cursor_].id(); }
  // The closest node not yet expanded, now marked expanded.
  std::uint32_t next() noexcept {
    Item& item = data_[cursor_];
    const std::uint32_t id = item.id();
    item.mark_expanded();
    while (cursor_ < size_ && data_[cursor_].expanded()) ++cursor_;
    return id;
  }
  float next_distance() const noexcept { return data_[cursor_].distance; }

 private:
  Item inline_items_[kInlineCap];
  std::vector<Item> heap_items_;
  Item* data_ = nullptr;
  std::size_t capacity_;
  std::size_t size_ = 0;
  std::size_t cursor_ = 0;
};

// Beam for indexes with tombstones: keeps deleted nodes in the sorted array so they still route
// searches, while bounding the beam by `capacity` live nodes. Eliminates the dual-heap fallback
// that otherwise slowed every search as soon as a single vector was deleted.
class TombstoneBeam {
 public:
  static constexpr std::size_t kRejected = std::numeric_limits<std::size_t>::max();
  struct Item {
    float distance;
    std::uint32_t id;
    bool expanded;
    bool deleted;
  };

  explicit TombstoneBeam(std::size_t capacity) : capacity_(std::max<std::size_t>(capacity, 1)) {
    items_.reserve(capacity_ + 32);
  }

  bool live_full() const noexcept { return live_ >= capacity_; }
  std::size_t live_size() const noexcept { return live_; }
  const std::vector<Item>& items() const noexcept { return items_; }
  float bound() const noexcept {
    return live_ >= capacity_ ? items_.back().distance : std::numeric_limits<float>::infinity();
  }

  // Returns kRejected if outside the beam; otherwise, for live nodes when check_k > 0, returns
  // whether the node landed in the best `check_k` live positions (< check_k if yes).
  std::size_t insert(float distance, std::uint32_t id, bool deleted, std::size_t check_k = 0) {
    if (live_ >= capacity_ && distance >= items_.back().distance) return kRejected;
    std::size_t lo = 0;
    for (std::size_t n = items_.size(); n > 0;) {
      const std::size_t half = n / 2;
      if (items_[lo + half].distance <= distance) {
        lo += half + 1;
        n -= half + 1;
      } else {
        n = half;
      }
    }
    items_.insert(items_.begin() + static_cast<std::ptrdiff_t>(lo), {distance, id, false, deleted});
    if (lo < cursor_) cursor_ = lo;
    if (!deleted) {
      ++live_;
      while (live_ > capacity_) {
        if (!items_.back().deleted) --live_;
        items_.pop_back();
      }
      if (live_ == capacity_) {
        while (!items_.empty() && items_.back().deleted) items_.pop_back();
      }
      if (cursor_ > items_.size()) cursor_ = items_.size();
      while (cursor_ < items_.size() && items_[cursor_].expanded) ++cursor_;
      if (check_k > 0) {
        std::size_t live_before = 0;
        for (std::size_t i = 0; i < lo; ++i) {
          if (!items_[i].deleted && ++live_before >= check_k) return check_k;
        }
        return live_before;
      }
    }
    return check_k;
  }

  bool has_next() const noexcept { return cursor_ < items_.size(); }
  std::pair<std::uint32_t, bool> next() noexcept {
    Item& item = items_[cursor_];
    item.expanded = true;
    const std::pair<std::uint32_t, bool> out{item.id, item.deleted};
    while (cursor_ < items_.size() && items_[cursor_].expanded) ++cursor_;
    return out;
  }

 private:
  std::vector<Item> items_;
  std::size_t capacity_;
  std::size_t live_ = 0;
  std::size_t cursor_ = 0;
};

// Snapshot I/O goes through 8 MiB chunks and memcpy. A 1M-node index is millions of small
// fields; per-call iostream overhead made loading several times slower than the disk.
constexpr std::size_t kIoChunk = std::size_t{8} << 20;

class ChunkedReader {
 public:
  explicit ChunkedReader(const std::string& path) : path_(path), file_(std::fopen(path.c_str(), "rb")) {
    if (file_ == nullptr) throw std::runtime_error("cannot open " + path);
    buffer_.resize(kIoChunk);
  }
  ~ChunkedReader() { std::fclose(file_); }
  ChunkedReader(const ChunkedReader&) = delete;
  ChunkedReader& operator=(const ChunkedReader&) = delete;

  void read(void* dst, std::size_t bytes) {
    auto* out = static_cast<char*>(dst);
    while (bytes > 0) {
      if (pos_ == end_) {
        end_ = std::fread(buffer_.data(), 1, buffer_.size(), file_);
        pos_ = 0;
        if (end_ == 0) throw std::runtime_error(path_ + ": unexpected end of file");
      }
      const std::size_t take = std::min(bytes, end_ - pos_);
      std::memcpy(out, buffer_.data() + pos_, take);
      pos_ += take;
      out += take;
      bytes -= take;
    }
  }
  template <typename T>
  T pod() {
    T value;
    read(&value, sizeof(T));
    return value;
  }
  template <typename T>
  void array(T* data, std::size_t count) {
    read(data, count * sizeof(T));
  }

 private:
  std::string path_;
  std::FILE* file_;
  std::vector<char> buffer_;
  std::size_t pos_ = 0;
  std::size_t end_ = 0;
};

class ChunkedWriter {
 public:
  explicit ChunkedWriter(const std::string& path) : path_(path), file_(std::fopen(path.c_str(), "wb")) {
    if (file_ == nullptr) throw std::runtime_error("cannot open " + path + " for writing");
    buffer_.reserve(kIoChunk);
  }
  ~ChunkedWriter() {
    if (file_ != nullptr) std::fclose(file_);
  }
  ChunkedWriter(const ChunkedWriter&) = delete;
  ChunkedWriter& operator=(const ChunkedWriter&) = delete;

  void write(const void* src, std::size_t bytes) {
    if (buffer_.size() + bytes > kIoChunk) flush();
    if (bytes >= kIoChunk) {
      put(src, bytes);
    } else {
      const auto* in = static_cast<const char*>(src);
      buffer_.insert(buffer_.end(), in, in + bytes);
    }
  }
  template <typename T>
  void pod(const T& value) {
    write(&value, sizeof(T));
  }
  template <typename T>
  void array(const T* data, std::size_t count) {
    write(data, count * sizeof(T));
  }
  // Flushes and closes, reporting any error (a failed close can mean lost data).
  void finish() {
    flush();
    const int result = std::fclose(file_);
    file_ = nullptr;
    if (result != 0) throw std::runtime_error("failed to write " + path_);
  }

 private:
  void flush() {
    put(buffer_.data(), buffer_.size());
    buffer_.clear();
  }
  void put(const void* data, std::size_t bytes) {
    if (bytes > 0 && std::fwrite(data, 1, bytes, file_) != bytes) throw std::runtime_error("failed to write " + path_);
  }

  std::string path_;
  std::FILE* file_;
  std::vector<char> buffer_;
};

// Largest M a snapshot may declare: far above any useful value, low enough that sizes can't overflow.
constexpr std::size_t kMaxM = 1024;

// Filtered search: Auto's choice of strategy (see choose_strategy), calibrated on SIFT1M on a
// dedicated server (bench/results/server/gold6226/sift1m-filter.json):
//  - Inline from a quarter of the nodes up: it walks the graph at almost full speed, and beat
//    TwoHop at equal recall from 30% (24% more queries per second at recall 0.95).
//  - Below 1.5%, TwoHop's walk falls apart (recall 0.91 at best at 1%, even at ef 320), so the
//    choice is between scoring every allowed vector and Inline, by estimated cost. Inline scores
//    about 90 * (ef / selectivity)^0.7 vectors (fitted, within 44%), at random places in memory;
//    a scan streams through the allowed rows at about half the cost per vector.
//  - In between, scan while the allowed set is small next to the beam, and TwoHop otherwise.
constexpr double kInlineSelectivity = 0.25;
constexpr double kTwoHopMinSelectivity = 0.015;
constexpr std::size_t kExactPerEf = 64;  // scan when allowed <= kExactPerEf * ef
constexpr double kInlineScale = 90;
constexpr double kInlineExponent = 0.7;
constexpr double kScanCostRatio = 0.5;  // a scanned vector's cost relative to one Inline scores

}  // namespace

std::string_view to_string(FilterStrategy strategy) noexcept {
  switch (strategy) {
    case FilterStrategy::Auto: return "auto";
    case FilterStrategy::Exact: return "exact";
    case FilterStrategy::Inline: return "inline";
    case FilterStrategy::TwoHop: return "two-hop";
  }
  return "unknown";
}

// Scores nodes against one query vector. With `adc` it reads only the node's SQ8 codes
// (asymmetric distance: the query stays in float, its dot product with the dequantized node is
// folded into per-dimension weights once); otherwise it uses full-precision vectors.
//   dot(q, x^) = sum_i q_i * (min_i + code_i * scale_i) = C + sum_i w_i * code_i
//   L2:  |q - x^|^2 = |q|^2 - 2 dot + |x^|^2      IP/cosine: 1 - dot
class HnswIndex::Scorer {
 public:
  Scorer(const HnswIndex& index, const float* query, bool adc) : index_(index), query_(query), adc_(adc) {
    // Where the full vectors live, resolved once per query: in the records (no quantization), in the
    // float copy, or in the 16-bit one. A lookup per node instead cost full-precision search 3-6%.
    dim_ = index.params_.dim;
    if (index.half_) {
      half_full_ = true;
      full_base_ = reinterpret_cast<const std::byte*>(index.half_.get());
      full_stride_ = dim_ * sizeof(std::uint16_t);
    } else if (!index.quantized()) {
      full_base_ = index.level0_.get();
      full_stride_ = index.node_stride_;
    } else if (index.full_) {
      full_base_ = reinterpret_cast<const std::byte*>(index.full_.get());
      full_stride_ = dim_ * sizeof(float);
    }
    if (!adc_) return;
    std::size_t dim = index.params_.dim;
    l2_ = index.params_.metric == Metric::L2;
    if (index.rabitq()) {
      for (const float c : index.rbq_center_) center_sq_ += c * c;
      if (index.four_bit()) {
        rabitq::prepare4(query, dim, index.rbq_center_.data(), index.rbq_signs_.data(), index.rbq_padded_,
                         index.sq4_kernels_.prepack_avx512, rbq4_);
        rbq4_mode_ = true;
        int_kernel_ = index.sq4_kernels_.dot1;
        int_kernel_x4_ = index.sq4_kernels_.dot4;
      } else {
        rabitq::prepare(query, dim, index.rbq_center_.data(), index.rbq_signs_.data(), index.rbq_padded_, rbq_);
        rbq_words_ = rabitq::words(index.rbq_padded_);
      }
      return;
    }
    if (index.params_.nav_dim != 0) {
      dim = index.params_.nav_dim;
      float* proj_ptr = proj_buf_;
      if (dim > kInlineProj) {
        projected_.resize(dim);
        proj_ptr = projected_.data();
      }
      index.project_query(query, proj_ptr);
      query = proj_ptr;
    }
    w_dim_ = dim;
    four_bit_ = index.four_bit();
    const bool use_int = index.sq8_int_dot_ != nullptr || four_bit_;
    float w_stack[kInlineDim];
    float* w_ptr = nullptr;
    if (!use_int) {
      weights_.resize(dim);
      w_ptr = weights_.data();
    } else if (dim <= kInlineDim) {
      w_ptr = w_stack;
    } else {
      weights_.resize(dim);
      w_ptr = weights_.data();
    }
    float c = 0.0f;
    float qq = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
      w_ptr[i] = query[i] * index.sq8_scale_[i];
      c += query[i] * index.sq8_min_[i];
      qq += query[i] * query[i];
    }
    if (index.params_.nav_dim != 0 && !index.nav_basis_.empty()) proj_norm_sq_ = qq;
    base_ = l2_ ? qq - 2.0f * c : 1.0f - c;
    if (!use_int) return;  // float SQ8 kernel
    // Integer kernel: single-pass top-(outliers + 1) selection to detect whether dominant outlier
    // weights exceed kOutlierRatio x rest_largest without a second pass over `dim`.
    outliers_ = std::min<std::size_t>({kMaxOutliers, dim / 12, dim});
    const std::size_t track = std::min(dim, outliers_ + 1);
    std::array<std::uint32_t, kMaxOutliers + 1> top{};
    std::array<float, kMaxOutliers + 1> top_abs{};
    std::size_t tracked = 0;
    for (std::size_t i = 0; track > 0 && i < dim; ++i) {
      const float a = std::abs(w_ptr[i]);
      if (tracked < track) {
        top[tracked] = static_cast<std::uint32_t>(i);
        top_abs[tracked] = a;
        ++tracked;
      } else if (a > top_abs[track - 1]) {
        top[track - 1] = static_cast<std::uint32_t>(i);
        top_abs[track - 1] = a;
      } else {
        continue;
      }
      for (std::size_t j = tracked - 1; j > 0 && top_abs[j] > top_abs[j - 1]; --j) {
        std::swap(top[j], top[j - 1]);
        std::swap(top_abs[j], top_abs[j - 1]);
      }
    }
    float largest = (outliers_ < tracked) ? top_abs[outliers_] : 0.0f;
    if (outliers_ > 0 && top_abs[0] <= kOutlierRatio * largest) {
      largest = top_abs[0];
      outliers_ = 0;
    } else if (outliers_ == 0 && tracked > 0) {
      largest = top_abs[0];
    }
    // Unused slots keep weight 0 (dimension 0), so scoring always runs all kMaxOutliers slots.
    for (std::size_t j = 0; j < outliers_; ++j) {
      outlier_dims_[j] = top[j];
      outlier_weights_[j] = w_ptr[top[j]];
    }
    const float max_w = static_cast<float>(four_bit_ ? kSq4IntWeightMax : kSq8IntWeightMax);
    w_scale_ = largest > 0.0f ? largest / max_w : 1.0f;
    const float inv = 1.0f / w_scale_;
    // 4-bit kernels run whole 32-code blocks: the padding codes are 0 and so are their weights.
    iw_dim_ = four_bit_ ? sq4::padded(dim) : dim;
    if (iw_dim_ <= kInlineDim) {
      iw_ptr_ = iw_buf_;
    } else {
      iweights_.resize(iw_dim_);
      iw_ptr_ = iweights_.data();
    }
    for (std::size_t i = 0; i < dim; ++i) {
      const float scaled = std::clamp(w_ptr[i] * inv, -max_w, max_w);
      iw_ptr_[i] = static_cast<std::int8_t>(std::lrint(scaled));
    }
    for (std::size_t i = dim; i < iw_dim_; ++i) iw_ptr_[i] = 0;
    for (std::size_t j = 0; j < outliers_; ++j) iw_ptr_[top[j]] = 0;  // scored exact in float
    if (four_bit_) {
      if (index.sq4_kernels_.prepack_avx512) sq4_prepack_weights_avx512(iw_ptr_, iw_dim_);
      int_kernel_ = index.sq4_kernels_.dot1;
      int_kernel_x4_ = index.sq4_kernels_.dot4;
    } else {
      int_kernel_ = index.sq8_int_dot_;
      int_kernel_x4_ = index.sq8_int_dot_x4_;
    }
  }

  float operator()(id_t id) const noexcept {
    if (rbq4_mode_) {
      const std::byte* rec = index_.record(id);
      const auto& f = *reinterpret_cast<const rabitq::Factors4*>(rec);
      const auto* codes = reinterpret_cast<const std::uint8_t*>(rec + sizeof(rabitq::Factors4));
      const std::int32_t dot = int_kernel_(rbq4_.iw.data(), codes, index_.rbq_padded_);
      const float est = rabitq::estimate4(rbq4_, dot, f);
      if (l2_) return f.norm * f.norm + rbq4_.norm * rbq4_.norm - 2.0f * f.norm * rbq4_.norm * est;
      return 1.0f - (f.norm * rbq4_.norm * est + f.dot_c + rbq4_.dot_c - center_sq_);
    }
    if (rbq_words_ != 0) {
      // RaBitQ: estimate <o, q> for the centred unit vectors, then the metric's distance.
      const std::byte* rec = index_.record(id);
      const auto& f = *reinterpret_cast<const rabitq::Factors*>(rec);
      const auto* bits = reinterpret_cast<const std::uint64_t*>(rec + sizeof(rabitq::Factors));
      const float est = rabitq::estimate(rbq_, index_.rabitq_ip_(bits, rbq_.planes.data(), rbq_words_), f);
      if (l2_) return f.norm * f.norm + rbq_.norm * rbq_.norm - 2.0f * f.norm * rbq_.norm * est;
      return 1.0f - (f.norm * rbq_.norm * est + f.dot_c + rbq_.dot_c - center_sq_);
    }
    if (adc_) {
      const std::uint8_t* codes = index_.codes_of(id);
      float dot;
      if (iw_ptr_ == nullptr) {
        dot = index_.sq8_dot_(weights_.data(), codes, w_dim_);
      } else {
        dot = w_scale_ * static_cast<float>(int_kernel_(iw_ptr_, codes, iw_dim_));
        if (outliers_ != 0) {
          dot += outlier_dot(codes);
        }
      }
      return l2_ ? base_ + index_.code_norm(id) - 2.0f * dot : base_ - dot;
    }
    return full(id);
  }

  // Hot-path specialized accessors (resolved once per query outside search_layer's inner loop).
  bool is_fast_full_float() const noexcept { return !adc_ && !half_full_; }
  bool is_fast_int() const noexcept { return adc_ && rbq_words_ == 0 && !rbq4_mode_ && iw_ptr_ != nullptr; }
  bool is_rbq4() const noexcept { return rbq4_mode_; }
  bool is_l2() const noexcept { return l2_; }
  bool has_outliers() const noexcept { return outliers_ != 0; }
  bool is_four_bit() const noexcept { return four_bit_; }
  bool can_score4() const noexcept {
    if (is_fast_full_float()) return index_.dist_x4_ != nullptr;
    if (is_fast_int() || rbq4_mode_) return int_kernel_x4_ != nullptr;
    return false;
  }
  void score4(id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) const noexcept {
    if (is_fast_full_float()) {
      index_.dist_x4_(query_,
                      reinterpret_cast<const float*>(full_base_ + static_cast<std::size_t>(id0) * full_stride_),
                      reinterpret_cast<const float*>(full_base_ + static_cast<std::size_t>(id1) * full_stride_),
                      reinterpret_cast<const float*>(full_base_ + static_cast<std::size_t>(id2) * full_stride_),
                      reinterpret_cast<const float*>(full_base_ + static_cast<std::size_t>(id3) * full_stride_),
                      dim_, out);
      return;
    }
    if (rbq4_mode_) {
      const std::byte* l0 = index_.level0_.get();
      const std::size_t stride = index_.node_stride_;
      const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
      const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
      const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
      const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
      const auto* c0 = reinterpret_cast<const std::uint8_t*>(r0 + sizeof(rabitq::Factors4));
      const auto* c1 = reinterpret_cast<const std::uint8_t*>(r1 + sizeof(rabitq::Factors4));
      const auto* c2 = reinterpret_cast<const std::uint8_t*>(r2 + sizeof(rabitq::Factors4));
      const auto* c3 = reinterpret_cast<const std::uint8_t*>(r3 + sizeof(rabitq::Factors4));
      std::int32_t dots[4];
      int_kernel_x4_(rbq4_.iw.data(), c0, c1, c2, c3, index_.rbq_padded_, dots);
      const std::byte* recs[4] = {r0, r1, r2, r3};
      for (int t = 0; t < 4; ++t) {
        const auto& f = *reinterpret_cast<const rabitq::Factors4*>(recs[t]);
        const float est = rabitq::estimate4(rbq4_, dots[t], f);
        out[t] = l2_ ? (f.norm * f.norm + rbq4_.norm * rbq4_.norm - 2.0f * f.norm * rbq4_.norm * est)
                     : (1.0f - (f.norm * rbq4_.norm * est + f.dot_c + rbq4_.dot_c - center_sq_));
      }
      return;
    }
    const std::byte* l0 = index_.level0_.get();
    const std::size_t stride = index_.node_stride_;
    const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
    const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
    const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
    const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
    const auto* c0 = reinterpret_cast<const std::uint8_t*>(r0 + sizeof(float));
    const auto* c1 = reinterpret_cast<const std::uint8_t*>(r1 + sizeof(float));
    const auto* c2 = reinterpret_cast<const std::uint8_t*>(r2 + sizeof(float));
    const auto* c3 = reinterpret_cast<const std::uint8_t*>(r3 + sizeof(float));
    std::int32_t dots[4];
    int_kernel_x4_(iw_ptr_, c0, c1, c2, c3, iw_dim_, dots);
    float d0 = w_scale_ * static_cast<float>(dots[0]);
    float d1 = w_scale_ * static_cast<float>(dots[1]);
    float d2 = w_scale_ * static_cast<float>(dots[2]);
    float d3 = w_scale_ * static_cast<float>(dots[3]);
    if (outliers_ != 0) {
      d0 += outlier_dot(c0);
      d1 += outlier_dot(c1);
      d2 += outlier_dot(c2);
      d3 += outlier_dot(c3);
    }
    if (l2_) {
      out[0] = base_ + *reinterpret_cast<const float*>(r0) - 2.0f * d0;
      out[1] = base_ + *reinterpret_cast<const float*>(r1) - 2.0f * d1;
      out[2] = base_ + *reinterpret_cast<const float*>(r2) - 2.0f * d2;
      out[3] = base_ + *reinterpret_cast<const float*>(r3) - 2.0f * d3;
    } else {
      out[0] = base_ - d0;
      out[1] = base_ - d1;
      out[2] = base_ - d2;
      out[3] = base_ - d3;
    }
  }
  const float* query_ptr() const noexcept { return query_; }
  const std::byte* full_base() const noexcept { return full_base_; }
  std::size_t full_stride() const noexcept { return full_stride_; }
  std::size_t full_dim() const noexcept { return dim_; }
  const std::int8_t* iw_ptr() const noexcept { return iw_ptr_; }
  std::size_t iw_dim() const noexcept { return iw_dim_; }
  Sq8IntDotFn int_kernel() const noexcept { return int_kernel_; }
  Sq8IntDotX4Fn int_kernel_x4() const noexcept { return int_kernel_x4_; }
  float w_scale() const noexcept { return w_scale_; }
  float base() const noexcept { return base_; }

  float outlier_dot(const std::uint8_t* codes) const noexcept {
    // A fixed count with independent sums: unrolled, without a chain of dependent adds.
    float part[4] = {};
    if (four_bit_) {
      for (std::size_t j = 0; j < kMaxOutliers; ++j) {
        part[j % 4] += outlier_weights_[j] * static_cast<float>(sq4::get(codes, outlier_dims_[j], w_dim_));
      }
    } else {
      for (std::size_t j = 0; j < kMaxOutliers; ++j) part[j % 4] += outlier_weights_[j] * static_cast<float>(codes[outlier_dims_[j]]);
    }
    return (part[0] + part[1]) + (part[2] + part[3]);
  }

  // The distance of `id` if it could matter, given that only distances below `bound` do. RaBitQ:
  // the estimate's error bound decides; a node that cannot beat `bound` keeps its (lower-bounded)
  // estimate and costs no full-vector read, any other is scored exactly, so the beam holds exact
  // distances only. Other modes score as usual. `exact` reports which happened.
  float bounded(id_t id, float bound, bool& exact) const noexcept {
    exact = rbq_words_ == 0 && !adc_;
    if (rbq_words_ == 0) return (*this)(id);
    const std::byte* rec = index_.record(id);
    const auto& f = *reinterpret_cast<const rabitq::Factors*>(rec);
    const auto* bits = reinterpret_cast<const std::uint64_t*>(rec + sizeof(rabitq::Factors));
    const float est = rabitq::estimate(rbq_, index_.rabitq_ip_(bits, rbq_.planes.data(), rbq_words_), f);
    const float scale = (l2_ ? 2.0f : 1.0f) * f.norm * rbq_.norm;
    const float d = l2_ ? f.norm * f.norm + rbq_.norm * rbq_.norm - 2.0f * f.norm * rbq_.norm * est
                        : 1.0f - (f.norm * rbq_.norm * est + f.dot_c + rbq_.dot_c - center_sq_);
    if (d - scale * rabitq::error_bound(f, index_.rbq_padded_) > bound) return d;
    exact = true;
    return full(id);
  }
  bool bounded_mode() const noexcept { return rbq_words_ != 0; }
  float projected_norm_sq() const noexcept { return proj_norm_sq_; }
  void fallback_to_exact() noexcept { adc_ = false; }
  // What the distance computation will read first, for prefetching.
  const void* address(id_t id) const noexcept {
    return adc_ ? static_cast<const void*>(index_.record(id)) : static_cast<const void*>(full_base_ + id * full_stride_);
  }

 private:
  const HnswIndex& index_;
  // The full-precision distance to node `id`.
  float full(id_t id) const noexcept {
    const std::byte* v = full_base_ + static_cast<std::size_t>(id) * full_stride_;
    if (half_full_) [[unlikely]] {
      return index_.dist_half_(query_, reinterpret_cast<const std::uint16_t*>(v), dim_);
    }
    return index_.dist_(query_, reinterpret_cast<const float*>(v), dim_);
  }

  const float* query_;
  bool adc_;
  const std::byte* full_base_ = nullptr;
  std::size_t full_stride_ = 0;
  std::size_t dim_ = 0;
  bool half_full_ = false;
  bool four_bit_ = false;
  bool l2_ = false;
  float base_ = 0.0f;
  float proj_norm_sq_ = -1.0f;
  static constexpr std::size_t kInlineProj = 512;
  static constexpr std::size_t kInlineDim = 512;
  float proj_buf_[kInlineProj];
  alignas(64) std::int8_t iw_buf_[kInlineDim];
  std::vector<float> projected_;  // nav_dim > kInlineProj fallback
  std::vector<float> weights_;    // float SQ8 or dim > kInlineDim fallback
  std::vector<std::int8_t> iweights_;  // integer SQ8 dim > kInlineDim fallback
  std::int8_t* iw_ptr_ = nullptr;
  std::size_t w_dim_ = 0;
  std::size_t iw_dim_ = 0;
  Sq8IntDotFn int_kernel_ = nullptr;
  Sq8IntDotX4Fn int_kernel_x4_ = nullptr;
  float w_scale_ = 1.0f;
  // Integer SQ8: the largest weights, kept exact (their int8 slots are 0).
  static constexpr std::size_t kMaxOutliers = 8;
  static constexpr float kOutlierRatio = 4.0f;
  std::size_t outliers_ = 0;
  std::array<std::uint32_t, kMaxOutliers> outlier_dims_{};
  std::array<float, kMaxOutliers> outlier_weights_{};
  rabitq::Query rbq_;
  rabitq::Query4 rbq4_;
  std::size_t rbq_words_ = 0;  // nonzero in 1-bit RaBitQ mode
  bool rbq4_mode_ = false;     // true in 4-bit Extended RaBitQ mode
  float center_sq_ = 0.0f;
};

void HnswIndex::AlignedFree::operator()(void* p) const noexcept { platform::aligned_free(p); }

namespace {

// Integer SQ8 where a SIMD integer kernel exists. EPZERO_SQ8_KERNEL=float keeps the float kernel
// (to compare the two on the same build). EPZERO_NO_BATCH4=1 disables 4-way batching (for A/B runs).
bool batch4_enabled() noexcept {
  const char* off = std::getenv("EPZERO_NO_BATCH4");
  return off == nullptr || off[0] == '\0' || std::string_view(off) == "0";
}

bool simd_has_sq8_int(SimdLevel level) noexcept {
  if (level == SimdLevel::AVX2 || level == SimdLevel::AVX512) return true;
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
  if (level == SimdLevel::NEON && platform::arm_cpu().dotprod) return true;
#endif
  return false;
}

Sq8IntDotFn choose_sq8_int_dot(SimdLevel level, std::size_t dim) noexcept {
  if (!simd_has_sq8_int(level)) return nullptr;
  if (const char* forced = std::getenv("EPZERO_SQ8_KERNEL"); forced != nullptr && std::string_view(forced) == "float") {
    return nullptr;
  }
  return get_sq8_int_dot_fn(level, dim);
}

Sq8IntDotX4Fn choose_sq8_int_dot_x4(SimdLevel level, std::size_t dim) noexcept {
  if (!batch4_enabled()) return nullptr;
  if (!simd_has_sq8_int(level)) return nullptr;
  if (const char* forced = std::getenv("EPZERO_SQ8_KERNEL"); forced != nullptr && std::string_view(forced) == "float") {
    return nullptr;
  }
  return get_sq8_int_dot_x4_fn(level, dim);
}

Sq8IntMatvec4Fn choose_sq8_int_matvec4(SimdLevel level, std::size_t dim) noexcept {
  if (!batch4_enabled()) return nullptr;
  if (!simd_has_sq8_int(level)) return nullptr;
  if (const char* forced = std::getenv("EPZERO_SQ8_KERNEL"); forced != nullptr && std::string_view(forced) == "float") {
    return nullptr;
  }
  return get_sq8_int_matvec4_fn(level, dim);
}

Sq4Kernels choose_sq4_kernels(SimdLevel level, std::size_t dim) noexcept {
  Sq4Kernels k = get_sq4_kernels(level, dim);
  if (!batch4_enabled()) k.dot4 = nullptr;
  return k;
}

}  // namespace

HnswIndex::HnswIndex(const HnswParams& params)
    : params_(params),
      simd_level_(active_simd_level()),
      dist_(get_distance_fn(params.metric, simd_level_)),
      dist_x4_(batch4_enabled() ? get_distance_x4_fn(params.metric, simd_level_) : nullptr),
      sq8_dot_(get_sq8_dot_fn(simd_level_)),
      sq8_int_dot_(choose_sq8_int_dot(simd_level_, params.nav_dim != 0 ? params.nav_dim : params.dim)),
      sq8_int_dot_x4_(choose_sq8_int_dot_x4(simd_level_, params.nav_dim != 0 ? params.nav_dim : params.dim)),
      sq8_int_matvec4_(choose_sq8_int_matvec4(simd_level_, params.dim)),
      sq4_kernels_(choose_sq4_kernels(simd_level_, sq4::padded(params.nav_dim != 0 ? params.nav_dim : params.dim))),
      rabitq_ip_(get_rabitq_ip_fn(simd_level_)),
      max_links0_(2 * params.M),
      level_mult_(params.M > 1 ? 1.0 / std::log(static_cast<double>(params.M)) : 1.0),
      rng_(params.seed) {
  if (params_.dim == 0) throw std::invalid_argument("dim must be > 0");
  if (params_.max_elements == 0) throw std::invalid_argument("max_elements must be > 0");
  if (params_.max_elements >= Beam::kExpandedBit) {
    throw std::invalid_argument("max_elements must fit in 31-bit node ids");
  }
  if (params_.M < 2) throw std::invalid_argument("M must be >= 2");
  if (params_.code_bits != 8 && params_.code_bits != 4) throw std::invalid_argument("code_bits must be 8 or 4");
  if (rabitq() && !four_bit() && !params_.keep_vectors) {
    throw std::invalid_argument("1-bit RaBitQ keeps the full vectors to re-rank (use code_bits=4 for compressed-only RaBitQ)");
  }
  rbq_padded_ = rabitq::padded_dim(params_.dim);
  if (rabitq() && four_bit()) {
    sq4_kernels_ = choose_sq4_kernels(simd_level_, rbq_padded_);
  }
  walk_full_ = std::getenv("EPZERO_WALK_FULL") != nullptr;  // diagnostics: walk at full precision
  if (params_.fast_build && !sq8()) throw std::invalid_argument("fast_build needs SQ8");
  if (params_.half_vectors && !(sq8() && params_.keep_vectors)) {
    throw std::invalid_argument("half_vectors needs SQ8 with keep_vectors");
  }
  if (four_bit() && !rabitq() && !(sq8() && params_.keep_vectors)) {
    throw std::invalid_argument("4-bit codes need SQ8 with keep_vectors or RaBitQ");
  }
  if (params_.nav_dim != 0) {
    if (!sq8() || !params_.keep_vectors) throw std::invalid_argument("nav_dim needs SQ8 with keep_vectors");
    if (params_.nav_dim >= params_.dim) throw std::invalid_argument("nav_dim must be less than dim");
    dot_ = get_distance_fn(Metric::InnerProduct, simd_level_);
  }

  // Record layout. None: [float x dim][links]. SQ8: [float norm][codes: a byte each, or two to a byte][links].
  // RaBitQ: [factors][bits, one per padded dimension][links].
  links0_offset_ = rabitq() ? rabitq_record_bytes()
                   : sq8()  ? round_up(sizeof(float) + code_bytes(), sizeof(id_t))
                            : params_.dim * sizeof(float);
  node_stride_ = round_up(links0_offset_ + (1 + max_links0_) * sizeof(id_t), 64);
  level0_ = allocate_level0();
  if (params_.half_vectors) {
    half_.reset(static_cast<std::uint16_t*>(allocate_block(params_.max_elements * params_.dim * sizeof(std::uint16_t))));
    dist_half_ = get_half_distance_fn(params_.metric, simd_level_);
    dist_half_x4_ = batch4_enabled() ? get_half_distance_x4_fn(params_.metric, simd_level_) : nullptr;
    half_to_float_ = get_half_to_float_fn(simd_level_);
    float_to_half_ = get_float_to_half_fn(simd_level_);
  } else if (quantized() && params_.keep_vectors) {
    full_.reset(static_cast<float*>(allocate_block(params_.max_elements * params_.dim * sizeof(float))));
  }

  upper_links_.resize(params_.max_elements);
  levels_.resize(params_.max_elements, 0);
  labels_.resize(params_.max_elements, 0);
  deleted_ = std::make_unique<std::uint8_t[]>(params_.max_elements);
  ready_ = std::make_unique<std::uint8_t[]>(params_.max_elements);
  node_locks_ = std::make_unique<PaddedMutex[]>(kLockStripes);
  visited_pool_ = std::make_unique<detail::VisitedPool>(params_.max_elements);
  label_to_id_.reserve(params_.max_elements);
}

HnswIndex::~HnswIndex() = default;

std::unique_ptr<std::byte[], HnswIndex::AlignedFree> HnswIndex::allocate_level0() const {
  return std::unique_ptr<std::byte[], AlignedFree>(
      static_cast<std::byte*>(allocate_block(node_stride_ * params_.max_elements)));
}

std::size_t HnswIndex::rabitq_record_bytes() const noexcept {
  return sizeof(rabitq::Factors) +
         (four_bit() ? sq4::bytes(rbq_padded_) : rabitq::words(rbq_padded_) * sizeof(std::uint64_t));
}

const float* HnswIndex::full_floats(id_t id, std::vector<float>& scratch) const {
  if (!half_) return full_vector(id);
  scratch.resize(params_.dim);
  // Vectorized: building with 16-bit vectors and no walk on directions prunes on full vectors, widening one
  // for every pair it compares, and a scalar loop here made that build 1.7x slower (GooAQ, 768-d).
  half_to_float_(half_vector(id), scratch.data(), params_.dim);
  return scratch.data();
}

const float* HnswIndex::full_vector(id_t id) const noexcept {
  if (!quantized()) return reinterpret_cast<const float*>(record(id));
  return full_ ? full_.get() + static_cast<std::size_t>(id) * params_.dim : nullptr;
}

HnswIndex::id_t* HnswIndex::links_of(id_t id, int layer) noexcept {
  if (layer == 0) return reinterpret_cast<id_t*>(level0_.get() + id * node_stride_ + links0_offset_);
  return upper_links_[id].get() + static_cast<std::size_t>(layer - 1) * (1 + params_.M);
}

const HnswIndex::id_t* HnswIndex::links_of(id_t id, int layer) const noexcept {
  return const_cast<HnswIndex*>(this)->links_of(id, layer);
}

bool HnswIndex::is_deleted(id_t id) const noexcept {
  return platform::load_acquire(deleted_[id]) != 0;
}

bool HnswIndex::is_ready(id_t id) const noexcept {
  return platform::load_acquire(ready_[id]) != 0;
}

// ---------------------------------------------------------------------------------------------
// Scalar quantization

void HnswIndex::train(const float* data, std::size_t n, std::size_t threads) {
  if (!quantized()) return;
  if (size() > 0) throw std::logic_error("train() must be called before the first add()");
  if (n == 0) throw std::invalid_argument("train() needs at least one vector");
  const std::size_t dim = params_.dim;
  if (rabitq()) {
    // The centroid of what gets stored, and the rotation's signs (fixed by the seed).
    std::vector<double> sum(dim, 0.0);
    std::vector<float> row(dim);
    for (std::size_t r = 0; r < n; ++r) {
      std::copy(data + r * dim, data + (r + 1) * dim, row.begin());
      if (params_.metric == Metric::Cosine) normalize(row.data(), dim);
      for (std::size_t i = 0; i < dim; ++i) sum[i] += row[i];
    }
    rbq_center_.resize(dim);
    for (std::size_t i = 0; i < dim; ++i) rbq_center_[i] = static_cast<float>(sum[i] / static_cast<double>(n));
    rbq_signs_ = rabitq::random_signs(rbq_padded_, params_.seed);
    return;
  }
  const auto stored = [&](std::size_t r, float* out) {  // train on what gets stored
    std::copy(data + r * dim, data + (r + 1) * dim, out);
    if (params_.metric == Metric::Cosine) normalize(out, dim);
  };
  if (params_.nav_dim != 0) {
    nav_basis_ = pca::top_directions(stored, n, dim, params_.nav_dim, params_.seed, threads);
    if (params_.nav_rotate) nav_basis_ = pca::rotate(nav_basis_, params_.nav_dim, dim, params_.seed, threads);
    prepare_query_projection();
  }
  fit_code_ranges(n, [&](std::size_t r, float* out) { stored(r, out); return true; }, threads);
}

void HnswIndex::fit_code_ranges(std::size_t n, const std::function<bool(std::size_t, float*)>& row_of, std::size_t threads) {
  // Each code's range over every row, in blocks of rows on all cores: with principal directions each
  // row is projected first, nav_dim x dim multiply-adds, which on one core took minutes at 1M rows.
  const std::size_t dim = params_.dim;
  const std::size_t codes = code_dim();
  std::vector<float> lo(codes, std::numeric_limits<float>::max());
  std::vector<float> hi(codes, std::numeric_limits<float>::lowest());
  constexpr std::size_t kBlock = 4096;
  std::mutex merge;
  parallel_for(0, (n + kBlock - 1) / kBlock, threads, [&](std::size_t block) {
    std::vector<float> block_lo(codes, std::numeric_limits<float>::max());
    std::vector<float> block_hi(codes, std::numeric_limits<float>::lowest());
    std::vector<float> row(dim);
    std::vector<float> walked(codes);
    for (std::size_t r = block * kBlock; r < std::min(n, (block + 1) * kBlock); ++r) {
      if (!row_of(r, row.data())) continue;
      if (params_.nav_dim != 0) project(row.data(), walked.data());
      const float* v = params_.nav_dim != 0 ? walked.data() : row.data();
      for (std::size_t i = 0; i < codes; ++i) {
        block_lo[i] = std::min(block_lo[i], v[i]);
        block_hi[i] = std::max(block_hi[i], v[i]);
      }
    }
    std::lock_guard lock(merge);
    for (std::size_t i = 0; i < codes; ++i) {
      lo[i] = std::min(lo[i], block_lo[i]);
      hi[i] = std::max(hi[i], block_hi[i]);
    }
  });
  if (lo.front() > hi.front()) throw std::invalid_argument("no vectors to fit the code ranges on");
  sq8_min_ = lo;
  sq8_scale_.resize(codes);
  for (std::size_t i = 0; i < codes; ++i) {
    const float range = hi[i] - lo[i];
    sq8_scale_[i] = range > 0.0f ? range / max_code() : 1.0f;
  }
}

double HnswIndex::code_error(std::size_t sample, std::size_t threads) const {
  if (!sq8() || !has_full_vectors() || size() == 0 || sample == 0) return 0.0;
  const std::size_t codes = code_dim();
  const std::size_t step = std::max<std::size_t>(1, size() / sample);
  const std::size_t picks = (size() + step - 1) / step;
  // The squared error of each pick's codes, and per code the sum and sum of squares, for the variance.
  constexpr std::size_t kBlock = 256;
  std::mutex merge;
  double error = 0.0;
  std::size_t counted = 0;
  std::vector<double> sum(codes, 0.0), squares(codes, 0.0);
  parallel_for(0, (picks + kBlock - 1) / kBlock, threads, [&](std::size_t block) {
    std::vector<float> scratch, walked(codes);
    std::vector<double> block_sum(codes, 0.0), block_squares(codes, 0.0);
    double block_error = 0.0;
    std::size_t block_counted = 0;
    for (std::size_t p = block * kBlock; p < std::min(picks, (block + 1) * kBlock); ++p) {
      const auto id = static_cast<id_t>(p * step);
      if (!is_ready(id) || is_deleted(id)) continue;
      const float* v = full_floats(id, scratch);
      if (params_.nav_dim != 0) {
        project(v, walked.data());
        v = walked.data();
      }
      const std::uint8_t* c = codes_of(id);
      for (std::size_t i = 0; i < codes; ++i) {
        const double x = v[i];
        const double e = x - (sq8_min_[i] + code_at(c, i) * sq8_scale_[i]);
        block_error += e * e;
        block_sum[i] += x;
        block_squares[i] += x * x;
      }
      ++block_counted;
    }
    std::lock_guard lock(merge);
    error += block_error;
    counted += block_counted;
    for (std::size_t i = 0; i < codes; ++i) {
      sum[i] += block_sum[i];
      squares[i] += block_squares[i];
    }
  });
  if (counted < 2) return 0.0;
  const auto n = static_cast<double>(counted);
  double variance = 0.0;
  for (std::size_t i = 0; i < codes; ++i) variance += std::max(0.0, squares[i] / n - (sum[i] / n) * (sum[i] / n));
  return variance > 0.0 ? error / n / variance : 0.0;
}

void HnswIndex::requantize(std::size_t threads) {
  if (!sq8()) throw std::logic_error("requantize() applies to SQ8 indexes");
  if (!has_full_vectors()) throw std::logic_error("requantize() needs the full vectors (keep_vectors)");
  if (live_count() == 0) throw std::logic_error("requantize() needs live vectors");
  const std::size_t dim = params_.dim;
  fit_code_ranges(size(), [&](std::size_t i, float* out) {
    const auto id = static_cast<id_t>(i);
    if (is_deleted(id)) return false;
    thread_local std::vector<float> scratch;
    std::memcpy(out, full_floats(id, scratch), dim * sizeof(float));
    return true;
  }, threads);
  // Deleted nodes too: searches still walk through them.
  parallel_for(0, size(), threads, [&](std::size_t i) {
    const auto id = static_cast<id_t>(i);
    thread_local std::vector<float> scratch;
    encode(full_floats(id, scratch), reinterpret_cast<std::uint8_t*>(record(id) + sizeof(float)),
           reinterpret_cast<float*>(record(id)));
  });
}

void HnswIndex::retrain_nav(std::size_t new_nav_dim, std::size_t threads) {
  if (!sq8()) throw std::logic_error("retrain_nav() applies to SQ8 indexes");
  if (!has_full_vectors()) throw std::logic_error("retrain_nav() needs the full vectors (keep_vectors)");
  const std::size_t live = live_count();
  if (live == 0) throw std::logic_error("retrain_nav() needs live vectors");
  const std::size_t dim = params_.dim;
  const std::size_t target_nav = (new_nav_dim != 0) ? new_nav_dim : params_.nav_dim;
  if (target_nav == 0 || target_nav >= dim) {
    throw std::invalid_argument("retrain_nav() requires 0 < nav_dim < dim");
  }

  const std::size_t n_slots = size();
  std::vector<id_t> live_ids;
  live_ids.reserve(live);
  for (std::size_t i = 0; i < n_slots; ++i) {
    const auto id = static_cast<id_t>(i);
    if (is_ready(id) && !is_deleted(id)) live_ids.push_back(id);
  }
  const auto live_row = [&](std::size_t i, float* out) {
    thread_local std::vector<float> scratch;
    std::memcpy(out, full_floats(live_ids[i], scratch), dim * sizeof(float));
  };

  // Fit new principal directions (and optional Haar rotation) on live vectors.
  std::vector<float> new_basis = pca::top_directions(live_row, live_ids.size(), dim, target_nav, params_.seed, threads);
  if (params_.nav_rotate) new_basis = pca::rotate(new_basis, target_nav, dim, params_.seed, threads);
  const DistanceFn ip_dot = dot_ != nullptr ? dot_ : get_distance_fn(Metric::InnerProduct, simd_level_);

  // Fit min/scale across all live vectors projected onto new_basis.
  std::vector<float> lo(target_nav, std::numeric_limits<float>::max());
  std::vector<float> hi(target_nav, std::numeric_limits<float>::lowest());
  constexpr std::size_t kBlock = 4096;
  std::mutex merge;
  parallel_for(0, (live_ids.size() + kBlock - 1) / kBlock, threads, [&](std::size_t block) {
    std::vector<float> block_lo(target_nav, std::numeric_limits<float>::max());
    std::vector<float> block_hi(target_nav, std::numeric_limits<float>::lowest());
    std::vector<float> scratch;
    std::vector<float> proj(target_nav);
    const std::size_t end = std::min(live_ids.size(), (block + 1) * kBlock);
    for (std::size_t p = block * kBlock; p < end; ++p) {
      const float* v = full_floats(live_ids[p], scratch);
      for (std::size_t r = 0; r < target_nav; ++r) {
        const float val = 1.0f - ip_dot(new_basis.data() + r * dim, v, dim);
        block_lo[r] = std::min(block_lo[r], val);
        block_hi[r] = std::max(block_hi[r], val);
      }
    }
    std::lock_guard lock(merge);
    for (std::size_t r = 0; r < target_nav; ++r) {
      lo[r] = std::min(lo[r], block_lo[r]);
      hi[r] = std::max(hi[r], block_hi[r]);
    }
  });
  const float top = max_code();
  std::vector<float> new_scale(target_nav);
  for (std::size_t r = 0; r < target_nav; ++r) {
    const float range = hi[r] - lo[r];
    new_scale[r] = range > 0.0f ? range / top : 1.0f;
  }

  auto encode_with = [&](const float* v, std::uint8_t* codes_out, float* norm_out, std::vector<float>& proj,
                         std::vector<std::uint8_t>& vals) {
    proj.resize(target_nav);
    for (std::size_t r = 0; r < target_nav; ++r) proj[r] = 1.0f - ip_dot(new_basis.data() + r * dim, v, dim);
    std::uint8_t* dst = codes_out;
    if (four_bit()) {
      vals.resize(target_nav);
      dst = vals.data();
    }
    float sum = 0.0f;
    for (std::size_t r = 0; r < target_nav; ++r) {
      const float q = std::nearbyint((proj[r] - lo[r]) / new_scale[r]);
      const auto code = static_cast<std::uint8_t>(std::clamp(q, 0.0f, top));
      dst[r] = code;
      const float decoded = lo[r] + code * new_scale[r];
      sum += decoded * decoded;
    }
    if (four_bit()) sq4::pack(vals.data(), target_nav, codes_out);
    *norm_out = sum;
  };

  if (target_nav == params_.nav_dim) {
    dot_ = ip_dot;
    nav_basis_ = std::move(new_basis);
    sq8_min_ = std::move(lo);
    sq8_scale_ = std::move(new_scale);
    prepare_query_projection();
    parallel_for(0, n_slots, threads, [&](std::size_t i) {
      const auto id = static_cast<id_t>(i);
      thread_local std::vector<float> scratch;
      encode(full_floats(id, scratch), reinterpret_cast<std::uint8_t*>(record(id) + sizeof(float)),
             reinterpret_cast<float*>(record(id)));
    });
  } else {
    // Strongly exception-safe reallocation: allocate and populate new_level0 before mutating members.
    const std::size_t old_stride = node_stride_;
    const std::size_t old_offset = links0_offset_;
    const std::size_t new_code_bytes = four_bit() ? sq4::bytes(target_nav) : target_nav;
    const std::size_t new_links0_offset = round_up(sizeof(float) + new_code_bytes, sizeof(id_t));
    const std::size_t new_stride = round_up(new_links0_offset + (1 + max_links0_) * sizeof(id_t), 64);
    std::unique_ptr<std::byte[], AlignedFree> new_level0(
        static_cast<std::byte*>(allocate_block(new_stride * params_.max_elements)));
    const std::byte* old = level0_.get();
    const std::size_t link_bytes = (1 + max_links0_) * sizeof(id_t);
    parallel_for(0, n_slots, threads, [&](std::size_t i) {
      const auto id = static_cast<id_t>(i);
      std::byte* rec = new_level0.get() + i * new_stride;
      std::memcpy(rec + new_links0_offset, old + i * old_stride + old_offset, link_bytes);
      thread_local std::vector<float> scratch, proj;
      thread_local std::vector<std::uint8_t> vals;
      encode_with(full_floats(id, scratch), reinterpret_cast<std::uint8_t*>(rec + sizeof(float)),
                  reinterpret_cast<float*>(rec), proj, vals);
    });
    params_.nav_dim = target_nav;
    links0_offset_ = new_links0_offset;
    node_stride_ = new_stride;
    dot_ = ip_dot;
    sq8_int_dot_ = choose_sq8_int_dot(simd_level_, target_nav);
    sq8_int_dot_x4_ = choose_sq8_int_dot_x4(simd_level_, target_nav);
    sq4_kernels_ = choose_sq4_kernels(simd_level_, sq4::padded(target_nav));
    nav_basis_ = std::move(new_basis);
    sq8_min_ = std::move(lo);
    sq8_scale_ = std::move(new_scale);
    level0_ = std::move(new_level0);
    prepare_query_projection();
  }

  // Refresh profile_.nav_variance so check_health() sees the newly fitted variance baseline.
  const std::size_t sample_n = std::min<std::size_t>(live_ids.size(), 5000);
  if (sample_n >= 2) {
    std::vector<float> sample_rows(sample_n * dim);
    parallel_for(0, sample_n, threads, [&](std::size_t i) {
      thread_local std::vector<float> scratch;
      const id_t id = live_ids[i * live_ids.size() / sample_n];
      std::memcpy(sample_rows.data() + i * dim, full_floats(id, scratch), dim * sizeof(float));
    });
    std::vector<double> mean(dim, 0.0);
    for (std::size_t i = 0; i < sample_n; ++i) {
      const float* v = sample_rows.data() + i * dim;
      for (std::size_t d = 0; d < dim; ++d) mean[d] += v[d];
    }
    for (double& m : mean) m /= static_cast<double>(sample_n);
    std::vector<double> tot(sample_n), held(sample_n);
    parallel_for(0, sample_n, threads, [&](std::size_t i) {
      const float* v = sample_rows.data() + i * dim;
      double t = 0.0, h = 0.0;
      for (std::size_t d = 0; d < dim; ++d) t += (v[d] - mean[d]) * (v[d] - mean[d]);
      for (std::size_t r = 0; r < params_.nav_dim; ++r) {
        const float* q = nav_basis_.data() + r * dim;
        double s = 0.0;
        for (std::size_t d = 0; d < dim; ++d) s += q[d] * (v[d] - mean[d]);
        h += s * s;
      }
      tot[i] = t;
      held[i] = h;
    });
    double t_sum = 0.0, h_sum = 0.0;
    for (std::size_t i = 0; i < sample_n; ++i) {
      t_sum += tot[i];
      h_sum += held[i];
    }
    profile_.nav_variance = t_sum > 0.0 ? static_cast<float>(std::min(1.0, h_sum / t_sum)) : 0.0f;
  }
}

void HnswIndex::set_code_bits(std::size_t bits, std::size_t threads) {
  if (bits != 8 && bits != 4) throw std::invalid_argument("code_bits must be 8 or 4");
  if (!sq8() || !has_full_vectors()) throw std::logic_error("set_code_bits() needs an SQ8 index with its full vectors");
  if (!trained()) throw std::logic_error("set_code_bits() needs a trained index");
  if (bits == params_.code_bits) return;
  // Strongly exception-safe reallocation: allocate the new block before mutating member fields.
  const std::size_t old_stride = node_stride_;
  const std::size_t old_offset = links0_offset_;
  const float old_top = max_code();
  const float new_top = bits == 4 ? 15.0f : 255.0f;
  const std::size_t new_code_bytes = bits == 4 ? sq4::bytes(code_dim()) : code_dim();
  const std::size_t new_links0_offset = round_up(sizeof(float) + new_code_bytes, sizeof(id_t));
  const std::size_t new_stride = round_up(new_links0_offset + (1 + max_links0_) * sizeof(id_t), 64);
  std::unique_ptr<std::byte[], AlignedFree> new_level0(
      static_cast<std::byte*>(allocate_block(new_stride * params_.max_elements)));

  const std::size_t old_bits = params_.code_bits;
  std::vector<float> old_scale = sq8_scale_;
  params_.code_bits = bits;
  for (float& scale : sq8_scale_) scale *= old_top / new_top;
  const std::byte* old = level0_.get();
  const std::size_t link_bytes = (1 + max_links0_) * sizeof(id_t);
  try {
    // Deleted nodes too: searches still walk through them.
    parallel_for(0, size(), threads, [&](std::size_t i) {
      std::byte* rec = new_level0.get() + i * new_stride;
      std::memcpy(rec + new_links0_offset, old + i * old_stride + old_offset, link_bytes);
      thread_local std::vector<float> scratch;
      encode(full_floats(static_cast<id_t>(i), scratch), reinterpret_cast<std::uint8_t*>(rec + sizeof(float)),
             reinterpret_cast<float*>(rec));
    });
  } catch (...) {
    params_.code_bits = old_bits;
    sq8_scale_ = std::move(old_scale);
    throw;
  }
  links0_offset_ = new_links0_offset;
  node_stride_ = new_stride;
  level0_ = std::move(new_level0);
}

void HnswIndex::project(const float* v, float* out) const noexcept {
  const std::size_t dim = params_.dim;
  for (std::size_t r = 0; r < params_.nav_dim; ++r) out[r] = 1.0f - dot_(nav_basis_.data() + r * dim, v, dim);
}

// A query's projection is only a starting point for 8-bit weights, so it doesn't need float precision.
// Rounding the directions and the query to 8 bits runs it on the integer SQ8 kernel, which takes a
// quarter of the memory and far fewer instructions: at 256 directions of 1,536 dimensions the float
// version is about 28 us per query, a large share of a short search.
void HnswIndex::prepare_query_projection() {
  if (params_.nav_dim == 0 || nav_basis_.empty() || sq8_int_dot_ == nullptr) return;
  const std::size_t dim = params_.dim;
  nav_ibasis_.resize(params_.nav_dim * dim);
  nav_iscale_.resize(params_.nav_dim);
  nav_isum_.resize(params_.nav_dim);
  nav_basis_t_.resize(dim * params_.nav_dim);
  for (std::size_t r = 0; r < params_.nav_dim; ++r) {
    const float* row = nav_basis_.data() + r * dim;
    float largest = 0.0f;
    for (std::size_t d = 0; d < dim; ++d) {
      largest = std::max(largest, std::abs(row[d]));
      nav_basis_t_[d * params_.nav_dim + r] = row[d];
    }
    const float max_w = static_cast<float>(kSq8IntWeightMax);
    const float scale = largest > 0.0f ? max_w / largest : 1.0f;
    std::int64_t sum = 0;
    for (std::size_t d = 0; d < dim; ++d) {
      const auto w = static_cast<std::int8_t>(std::lrint(std::clamp(row[d] * scale, -max_w, max_w)));
      nav_ibasis_[r * dim + d] = w;
      sum += w;
    }
    nav_iscale_[r] = 1.0f / scale;
    nav_isum_[r] = sum;
  }
}

void HnswIndex::project_query(const float* query, float* out) const {
  if (nav_ibasis_.empty()) {
    project(query, out);
    return;
  }
  const std::size_t dim = params_.dim;
  const std::size_t nav = params_.nav_dim;
  // Single-pass top-(outliers + 1) selection (same rule as Scorer) so dominant query outliers
  // don't crush remaining coordinates when quantized to uint8.
  constexpr std::size_t kMaxOutliers = 8;
  constexpr float kOutlierRatio = 4.0f;
  std::size_t outliers = std::min<std::size_t>({kMaxOutliers, dim / 12, dim});
  const std::size_t track = std::min(dim, outliers + 1);
  std::array<std::uint32_t, kMaxOutliers + 1> top{};
  std::array<float, kMaxOutliers + 1> top_abs{};
  std::size_t tracked = 0;
  for (std::size_t i = 0; track > 0 && i < dim; ++i) {
    const float a = std::abs(query[i]);
    if (tracked < track) {
      top[tracked] = static_cast<std::uint32_t>(i);
      top_abs[tracked] = a;
      ++tracked;
    } else if (a > top_abs[track - 1]) {
      top[track - 1] = static_cast<std::uint32_t>(i);
      top_abs[track - 1] = a;
    } else {
      continue;
    }
    for (std::size_t j = tracked - 1; j > 0 && top_abs[j] > top_abs[j - 1]; --j) {
      std::swap(top[j], top[j - 1]);
      std::swap(top_abs[j], top_abs[j - 1]);
    }
  }
  float largest = (outliers < tracked) ? top_abs[outliers] : 0.0f;
  if (outliers > 0 && top_abs[0] <= kOutlierRatio * largest) {
    largest = top_abs[0];
    outliers = 0;
  } else if (outliers == 0 && tracked > 0) {
    largest = top_abs[0];
  }
  const float to_code = largest > 0.0f ? 127.0f / largest : 1.0f;
  constexpr std::size_t kStackDim = 2048;
  alignas(64) std::uint8_t stack_codes[kStackDim];
  thread_local std::vector<std::uint8_t> heap_codes;
  std::uint8_t* codes = stack_codes;
  if (dim > kStackDim) {
    heap_codes.resize(dim);
    codes = heap_codes.data();
  }
  for (std::size_t d = 0; d < dim; ++d) {
    const float scaled = std::clamp(query[d] * to_code, -127.0f, 127.0f);
    codes[d] = static_cast<std::uint8_t>(std::lrint(scaled) + 128);
  }
  for (std::size_t j = 0; j < outliers; ++j) codes[top[j]] = 128;  // zeroed in the integer dot; added exact below
  const float from_code = 1.0f / to_code;
  std::size_t r = 0;
  if (sq8_int_matvec4_ != nullptr) {
    for (; r + 4 <= nav; r += 4) {
      std::int32_t dots[4];
      sq8_int_matvec4_(nav_ibasis_.data() + (r + 0) * dim, nav_ibasis_.data() + (r + 1) * dim,
                       nav_ibasis_.data() + (r + 2) * dim, nav_ibasis_.data() + (r + 3) * dim, codes, dim, dots);
      for (std::size_t t = 0; t < 4; ++t) {
        const std::int64_t dot = static_cast<std::int64_t>(dots[t]) - 128 * nav_isum_[r + t];
        out[r + t] = static_cast<float>(dot) * nav_iscale_[r + t] * from_code;
      }
    }
  }
  for (; r < nav; ++r) {
    const std::int64_t dot = sq8_int_dot_(nav_ibasis_.data() + r * dim, codes, dim) - 128 * nav_isum_[r];
    out[r] = static_cast<float>(dot) * nav_iscale_[r] * from_code;
  }
  // Contiguous column accumulation over transposed nav_basis_t_ avoids scattered strided reads across nav_basis_.
  for (std::size_t j = 0; j < outliers; ++j) {
    const float qv = query[top[j]];
    const float* col = nav_basis_t_.data() + static_cast<std::size_t>(top[j]) * nav;
    for (std::size_t r = 0; r < nav; ++r) out[r] += col[r] * qv;
  }
}

void HnswIndex::encode(const float* v, std::uint8_t* codes, float* norm) const noexcept {
  thread_local std::vector<float> walked;
  if (params_.nav_dim != 0) {
    walked.resize(params_.nav_dim);
    project(v, walked.data());
    v = walked.data();
  }
  thread_local std::vector<std::uint8_t> values;
  std::uint8_t* out = codes;
  if (four_bit()) {
    values.resize(code_dim());
    out = values.data();
  }
  float sum = 0.0f;
  const float top = max_code();
  for (std::size_t i = 0; i < code_dim(); ++i) {
    const float q = std::nearbyint((v[i] - sq8_min_[i]) / sq8_scale_[i]);
    const auto code = static_cast<std::uint8_t>(std::clamp(q, 0.0f, top));
    out[i] = code;
    const float decoded = sq8_min_[i] + code * sq8_scale_[i];
    sum += decoded * decoded;
  }
  if (four_bit()) sq4::pack(values.data(), code_dim(), codes);
  *norm = sum;  // |x^|^2 of the dequantized vector, so ADC distances are self-consistent
}

void HnswIndex::decode(id_t id, float* out) const noexcept {
  if (rabitq()) {
    thread_local std::vector<float> scratch;
    scratch.resize(rbq_padded_);
    const std::byte* rec = record(id);
    if (four_bit()) {
      const auto& f = *reinterpret_cast<const rabitq::Factors4*>(rec);
      const auto* codes = reinterpret_cast<const std::uint8_t*>(rec + sizeof(rabitq::Factors4));
      rabitq::decode4(codes, f, rbq_center_.data(), rbq_signs_.data(), params_.dim, rbq_padded_, out, scratch.data());
    } else {
      const auto& f = *reinterpret_cast<const rabitq::Factors*>(rec);
      const auto* bits = reinterpret_cast<const std::uint64_t*>(rec + sizeof(rabitq::Factors));
      rabitq::decode1(bits, f, rbq_center_.data(), rbq_signs_.data(), params_.dim, rbq_padded_, out, scratch.data());
    }
    return;
  }
  const std::uint8_t* codes = codes_of(id);
  // One loop per width, so the 8-bit one stays vectorized: building on codes decodes two nodes for every
  // candidate pair it prunes.
  const std::size_t dim = code_dim();
  if (four_bit()) {
    sq4::decode_affine(codes, dim, sq8_min_.data(), sq8_scale_.data(), out);
  } else {
    for (std::size_t i = 0; i < dim; ++i) out[i] = sq8_min_[i] + codes[i] * sq8_scale_[i];
  }
}

std::uint8_t HnswIndex::code_at(const std::uint8_t* codes, std::size_t i) const noexcept {
  return four_bit() ? sq4::get(codes, i, code_dim()) : codes[i];
}

bool HnswIndex::folds_pairs() const noexcept {
  return !(has_full_vectors() && (!params_.fast_build || build_exact_ || params_.nav_dim == 0)) && sq8() &&
         !four_bit() && sq8_dot_ != nullptr;
}

// a^.b^ = sum_i a^_i (min_i + code_i scale_i) = offset + sum_i weight_i code_i, with a^ node a's dequantized
// codes: the same folding as a query's (Scorer), so each pair reads b's codes once instead of decoding both.
HnswIndex::FoldedNode HnswIndex::fold_node(id_t id, float* weights) const noexcept {
  FoldedNode out;
  out.id = id;
  if (!folds_pairs()) return out;
  const std::uint8_t* codes = codes_of(id);
  float offset = 0.0f;
  for (std::size_t i = 0; i < code_dim(); ++i) {
    const float decoded = sq8_min_[i] + codes[i] * sq8_scale_[i];
    weights[i] = decoded * sq8_scale_[i];
    offset += decoded * sq8_min_[i];
  }
  out.weights = weights;
  out.offset = offset;
  out.norm = code_norm(id);
  return out;
}

float HnswIndex::pair_distance(const FoldedNode& a, id_t b) const noexcept {
  if (a.weights == nullptr) return pair_distance(a.id, b);
  const float dot = a.offset + sq8_dot_(a.weights, codes_of(b), code_dim());
  return params_.metric == Metric::L2 ? a.norm + code_norm(b) - 2.0f * dot : 1.0f - dot;
}

float HnswIndex::pair_distance(id_t a, id_t b) const noexcept {
  // Building on nav_dim codes prunes on them too, as a scan of dim floats is the cost it avoids. With a
  // code per dimension it doesn't: decoding two nodes costs more than reading their vectors (2-3× the
  // build time on GloVe-100, SIFT1M and DBpedia, at the same recall).
  if (has_full_vectors() && (!params_.fast_build || build_exact_ || params_.nav_dim == 0)) {
    if (!half_) return dist_(full_vector(a), full_vector(b), params_.dim);
    thread_local std::vector<float> scratch;
    return full_distance(full_floats(a, scratch), b);
  }
  thread_local std::vector<float> va, vb;
  va.resize(code_dim());
  vb.resize(code_dim());
  decode(a, va.data());
  decode(b, vb.data());
  return dist_(va.data(), vb.data(), code_dim());
}

// ---------------------------------------------------------------------------------------------
// Graph

int HnswIndex::random_level() {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  double u;
  {
    std::lock_guard lock(rng_lock_);
    u = uniform(rng_);
  }
  // l = floor(-ln(U) * mL) with U in (0, 1]; P(level >= l) = M^-l.
  const double level = -std::log(1.0 - u) * level_mult_;
  return std::min(static_cast<int>(level), kMaxLevel);
}

void HnswIndex::copy_links(id_t id, int layer, std::vector<id_t>& out) const {
  const id_t* links = links_of(id, layer);
  const id_t count = load_link(links[0]);
  out.resize(count);
  for (id_t i = 0; i < count; ++i) out[i] = load_link(links[1 + i]);
}

void HnswIndex::write_links(id_t id, int layer, const std::vector<Candidate>& neighbors) noexcept {
  id_t* links = links_of(id, layer);
  // Slots first, then the count: a concurrent reader sees either the old list or the new one
  // with some slots already replaced, and every slot always holds a valid node id.
  for (std::size_t j = 0; j < neighbors.size(); ++j) store_link(links[1 + j], neighbors[j].id);
  store_link(links[0], static_cast<id_t>(neighbors.size()));
}

int HnswIndex::max_level() const noexcept {
  const std::uint64_t entry = entry_.load(std::memory_order_acquire);
  return static_cast<int>(entry >> 32) - 1;
}

HnswIndex::id_t HnswIndex::greedy_descend(const Scorer& scorer, id_t entry, int from_layer, int to_layer,
                                          SearchStats& stats, SearchTrace* trace) const {
  id_t current = entry;
  float current_dist = scorer(current);
  ++stats.distance_computations;

  for (int layer = from_layer; layer > to_layer; --layer) {
    bool improved = true;
    while (improved) {
      improved = false;
      const id_t expanding = current;
      const id_t* links = links_of(expanding, layer);
      const id_t count = load_link(links[0]);
      ++stats.nodes_expanded;
      // Upper-layer nodes are scattered through memory: request them all before scoring any, so
      // their cache misses overlap instead of being paid one after another.
      for (id_t i = 0; i < count; ++i) prefetch_lines(scorer.address(load_link(links[1 + i])), prefetch_lines_);
      for (id_t i = 0; i < count; ++i) {
        const id_t neighbor = load_link(links[1 + i]);
        const float d = scorer(neighbor);
        ++stats.distance_computations;
        const bool closer = d < current_dist;
        if (trace != nullptr) {
          trace->events.push_back({static_cast<std::uint32_t>(layer), labels_[expanding], labels_[neighbor], d, closer});
        }
        if (closer) {  // deleted nodes still route: they are only excluded from results
          current = neighbor;
          current_dist = d;
          improved = true;
        }
      }
    }
  }
  return current;
}

void HnswIndex::set_prefetch(std::size_t depth, std::size_t lines) noexcept {
  prefetch_depth_ = depth;
  prefetch_lines_ = lines;
}

std::pair<std::size_t, std::size_t> HnswIndex::tune_prefetch(const float* queries, std::size_t n, std::size_t k,
                                                             std::size_t ef, std::size_t rerank, float rerank_z) {
  constexpr std::size_t kAll = std::numeric_limits<std::size_t>::max();
  if (n == 0 || size() == 0) return prefetch_settings();
  // What one scored node reads: its codes (quantized) or its full vector.
  const std::size_t bytes = sq8() ? code_bytes() + sizeof(float) : rabitq() ? rabitq_record_bytes() : params_.dim * sizeof(float);
  const std::size_t max_lines = std::max<std::size_t>(1, (bytes + 63) / 64);
  std::vector<std::pair<std::size_t, std::size_t>> grid = {{kAll, 1}};  // the default first
  for (const std::size_t depth : {kAll, std::size_t{16}, std::size_t{8}, std::size_t{4}, std::size_t{2}}) {
    // Always every line of a node: a record of 3, 5 or 7 lines must be able to prefetch all of them.
    for (const std::size_t lines : {std::size_t{1}, std::size_t{2}, std::size_t{4}, max_lines}) {
      if (lines > max_lines || (depth == kAll && lines == 1)) continue;
      const std::pair setting{depth, lines};
      if (std::find(grid.begin(), grid.end(), setting) == grid.end()) grid.push_back(setting);
    }
  }
  const SearchOptions search_opts{.ef = ef, .rerank = rerank, .rerank_z = rerank_z};
  const auto time_pass = [&] {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t q = 0; q < n; ++q) search(queries + q * params_.dim, k, search_opts);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  time_pass();  // warm the caches
  std::vector<double> best(grid.size(), std::numeric_limits<double>::infinity());
  for (int round = 0; round < 3; ++round) {  // interleaved, so drift affects every setting alike
    for (std::size_t g = 0; g < grid.size(); ++g) {
      set_prefetch(grid[g].first, grid[g].second);
      best[g] = std::min(best[g], time_pass());
    }
  }
  std::size_t pick = 0;
  for (std::size_t g = 1; g < grid.size(); ++g) {
    if (best[g] < best[pick]) pick = g;
  }
  if (best[pick] > 0.97 * best[0]) pick = 0;  // within 3% of the default: keep the default
  set_prefetch(grid[pick].first, grid[pick].second);
  return grid[pick];
}

std::vector<HnswIndex::Candidate> HnswIndex::search_layer(const Scorer& scorer, id_t entry, std::size_t ef,
                                                          int layer, SearchStats& stats, SearchTrace* trace,
                                                          bool keep_deleted, std::size_t k, std::size_t patience) const {
  // Tombstoned nodes are explored (they keep the graph connected) but never kept as results, so
  // with deletions the beam must fill up with live nodes before it may stop: that bookkeeping
  // lives in search_layer_tombstones.
  if (!keep_deleted && deleted_count_.load(std::memory_order_relaxed) > 0) {
    return search_layer_tombstones(scorer, entry, ef, layer, stats, trace, k, patience);
  }
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  auto visited = visited_pool_->acquire();
  Beam beam(ef);

  constexpr std::size_t kStackBatch = 128;
  id_t stack_batch[kStackBatch];
  std::vector<id_t> heap_batch;
  id_t* batch = stack_batch;
  if (max_links0_ > kStackBatch) {
    heap_batch.resize(max_links0_);
    batch = heap_batch.data();
  }

  const std::size_t pref_depth = prefetch_depth_;
  const std::size_t pref_lines = prefetch_lines_;
  const bool use_patience = patience > 0;

  // Specialized zero-branch inner loops (dispatched once per query when not tracing and not RaBitQ).
  const auto run_fast_impl = [&](auto count_full_tag, auto patience_tag, auto&& score_fn, auto&& addr_fn) {
    constexpr bool kCountFull = decltype(count_full_tag)::value;
    constexpr bool kUsePatience = decltype(patience_tag)::value;
    const float entry_dist = score_fn(entry);
    ++stats.distance_computations;
    if constexpr (kCountFull) ++stats.full_distance_computations;
    visited->test_and_set(entry);
    beam.insert(entry_dist, entry);

    std::size_t unchanged = 0;
    while (beam.has_next()) {
      if constexpr (kUsePatience) {
        if (unchanged >= patience) break;
      }
      const id_t current = beam.next();
      if (layer == 0 && beam.has_next()) prefetch(links_of(beam.peek_next(), 0));
      bool improved = false;

      const id_t* links = links_of(current, layer);
      const id_t count = load_link(links[0]);
      ++stats.nodes_expanded;

      std::size_t pending = 0;
      for (id_t i = 0; i < count; ++i) {
        const id_t neighbor = load_link(links[1 + i]);
        if (visited->test_and_set(neighbor)) continue;
        batch[pending++] = neighbor;
        if (pending <= pref_depth) prefetch_lines(addr_fn(neighbor), pref_lines);
      }

      stats.distance_computations += pending;
      if constexpr (kCountFull) stats.full_distance_computations += pending;
      for (std::size_t j = 0; j < pending; ++j) {
        if (pending - j > pref_depth) prefetch_lines(addr_fn(batch[j + pref_depth]), pref_lines);
        const id_t neighbor = batch[j];
        const float d = score_fn(neighbor);
        const std::size_t at = beam.insert(d, neighbor);
        if constexpr (kUsePatience) improved |= at < k;
      }
      if constexpr (kUsePatience) unchanged = improved ? 0 : unchanged + 1;
    }
  };

  const auto run_fast = [&](auto count_full_tag, auto&& score_fn, auto&& addr_fn) {
    if (use_patience) {
      run_fast_impl(count_full_tag, std::true_type{}, score_fn, addr_fn);
    } else {
      run_fast_impl(count_full_tag, std::false_type{}, score_fn, addr_fn);
    }
  };

  const auto run_fast_x4_impl = [&](auto count_full_tag, auto patience_tag, auto&& score1_fn, auto&& score4_fn,
                                    auto&& addr_fn) {
    constexpr bool kCountFull = decltype(count_full_tag)::value;
    constexpr bool kUsePatience = decltype(patience_tag)::value;
    const float entry_dist = score1_fn(entry);
    ++stats.distance_computations;
    if constexpr (kCountFull) ++stats.full_distance_computations;
    visited->test_and_set(entry);
    beam.insert(entry_dist, entry);

    std::size_t unchanged = 0;
    while (beam.has_next()) {
      if constexpr (kUsePatience) {
        if (unchanged >= patience) break;
      }
      const id_t current = beam.next();
      if (layer == 0 && beam.has_next()) prefetch(links_of(beam.peek_next(), 0));
      bool improved = false;

      const id_t* links = links_of(current, layer);
      const id_t count = load_link(links[0]);
      ++stats.nodes_expanded;

      std::size_t pending = 0;
      for (id_t i = 0; i < count; ++i) {
        const id_t neighbor = load_link(links[1 + i]);
        if (visited->test_and_set(neighbor)) continue;
        batch[pending++] = neighbor;
        if (pending <= pref_depth) prefetch_lines(addr_fn(neighbor), pref_lines);
      }

      stats.distance_computations += pending;
      if constexpr (kCountFull) stats.full_distance_computations += pending;
      std::size_t j = 0;
      for (; j + 4 <= pending; j += 4) {
        if (pending - j > pref_depth) {
          const std::size_t n_pref = std::min<std::size_t>(4, pending - j - pref_depth);
          for (std::size_t p = 0; p < n_pref; ++p) prefetch_lines(addr_fn(batch[j + pref_depth + p]), pref_lines);
        }
        float dists[4];
        score4_fn(batch[j], batch[j + 1], batch[j + 2], batch[j + 3], dists);
        for (std::size_t t = 0; t < 4; ++t) {
          const std::size_t at = beam.insert(dists[t], batch[j + t]);
          if constexpr (kUsePatience) improved |= at < k;
        }
      }
      for (; j < pending; ++j) {
        if (pending - j > pref_depth) prefetch_lines(addr_fn(batch[j + pref_depth]), pref_lines);
        const id_t neighbor = batch[j];
        const float d = score1_fn(neighbor);
        const std::size_t at = beam.insert(d, neighbor);
        if constexpr (kUsePatience) improved |= at < k;
      }
      if constexpr (kUsePatience) unchanged = improved ? 0 : unchanged + 1;
    }
  };

  const auto run_fast_x4 = [&](auto&& score1_fn, auto&& score4_fn, auto&& addr_fn) {
    if (use_patience) {
      run_fast_x4_impl(std::false_type{}, std::true_type{}, score1_fn, score4_fn, addr_fn);
    } else {
      run_fast_x4_impl(std::false_type{}, std::false_type{}, score1_fn, score4_fn, addr_fn);
    }
  };

  if (trace == nullptr && scorer.is_fast_full_float()) {
    const DistanceFn dist = dist_;
    const DistanceX4Fn dist4 = dist_x4_;
    const float* q = scorer.query_ptr();
    const std::byte* base = scorer.full_base();
    const std::size_t stride = scorer.full_stride();
    const std::size_t dim = scorer.full_dim();
    const auto s1 = [=](id_t id) noexcept {
      return dist(q, reinterpret_cast<const float*>(base + static_cast<std::size_t>(id) * stride), dim);
    };
    const auto addr = [=](id_t id) noexcept -> const void* { return base + static_cast<std::size_t>(id) * stride; };
    if (dist4 != nullptr) {
      const auto s4 = [=](id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) noexcept {
        dist4(q, reinterpret_cast<const float*>(base + static_cast<std::size_t>(id0) * stride),
              reinterpret_cast<const float*>(base + static_cast<std::size_t>(id1) * stride),
              reinterpret_cast<const float*>(base + static_cast<std::size_t>(id2) * stride),
              reinterpret_cast<const float*>(base + static_cast<std::size_t>(id3) * stride), dim, out);
      };
      if (use_patience) {
        run_fast_x4_impl(std::true_type{}, std::true_type{}, s1, s4, addr);
      } else {
        run_fast_x4_impl(std::true_type{}, std::false_type{}, s1, s4, addr);
      }
    } else {
      run_fast(std::true_type{}, s1, addr);
    }
  } else if (trace == nullptr && scorer.is_fast_int()) {
    const std::byte* l0 = level0_.get();
    const std::size_t stride = node_stride_;
    const std::int8_t* iw = scorer.iw_ptr();
    const std::size_t iw_dim = scorer.iw_dim();
    const Sq8IntDotFn kernel = scorer.int_kernel();
    const Sq8IntDotX4Fn kernel4 = scorer.int_kernel_x4();
    const float w_scale = scorer.w_scale();
    const float base_val = scorer.base();
    const auto addr = [=](id_t id) noexcept -> const void* { return l0 + static_cast<std::size_t>(id) * stride; };
    if (!scorer.has_outliers()) {
      if (scorer.is_l2()) {
        const auto s1 = [=](id_t id) noexcept {
          const std::byte* rec = l0 + static_cast<std::size_t>(id) * stride;
          const float dot = w_scale * static_cast<float>(kernel(iw, reinterpret_cast<const std::uint8_t*>(rec + sizeof(float)), iw_dim));
          return base_val + *reinterpret_cast<const float*>(rec) - 2.0f * dot;
        };
        if (kernel4 != nullptr) {
          const float neg2_scale = -2.0f * w_scale;
          run_fast_x4(
              s1,
              [=](id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) noexcept {
                const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
                const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
                const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
                const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
                std::int32_t dots[4];
                kernel4(iw, reinterpret_cast<const std::uint8_t*>(r0 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r1 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r2 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r3 + sizeof(float)), iw_dim, dots);
                out[0] = base_val + *reinterpret_cast<const float*>(r0) + neg2_scale * static_cast<float>(dots[0]);
                out[1] = base_val + *reinterpret_cast<const float*>(r1) + neg2_scale * static_cast<float>(dots[1]);
                out[2] = base_val + *reinterpret_cast<const float*>(r2) + neg2_scale * static_cast<float>(dots[2]);
                out[3] = base_val + *reinterpret_cast<const float*>(r3) + neg2_scale * static_cast<float>(dots[3]);
              },
              addr);
        } else {
          run_fast(std::false_type{}, s1, addr);
        }
      } else {
        const auto s1 = [=](id_t id) noexcept {
          const std::byte* rec = l0 + static_cast<std::size_t>(id) * stride;
          const float dot = w_scale * static_cast<float>(kernel(iw, reinterpret_cast<const std::uint8_t*>(rec + sizeof(float)), iw_dim));
          return base_val - dot;
        };
        if (kernel4 != nullptr) {
          run_fast_x4(
              s1,
              [=](id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) noexcept {
                const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
                const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
                const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
                const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
                std::int32_t dots[4];
                kernel4(iw, reinterpret_cast<const std::uint8_t*>(r0 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r1 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r2 + sizeof(float)),
                        reinterpret_cast<const std::uint8_t*>(r3 + sizeof(float)), iw_dim, dots);
                out[0] = base_val - w_scale * static_cast<float>(dots[0]);
                out[1] = base_val - w_scale * static_cast<float>(dots[1]);
                out[2] = base_val - w_scale * static_cast<float>(dots[2]);
                out[3] = base_val - w_scale * static_cast<float>(dots[3]);
              },
              addr);
        } else {
          run_fast(std::false_type{}, s1, addr);
        }
      }
    } else if (scorer.is_l2()) {
      const auto s1 = [&, l0, stride, iw, iw_dim, kernel, w_scale, base_val](id_t id) noexcept {
        const std::byte* rec = l0 + static_cast<std::size_t>(id) * stride;
        const auto* codes = reinterpret_cast<const std::uint8_t*>(rec + sizeof(float));
        const float dot = w_scale * static_cast<float>(kernel(iw, codes, iw_dim)) + scorer.outlier_dot(codes);
        return base_val + *reinterpret_cast<const float*>(rec) - 2.0f * dot;
      };
      if (kernel4 != nullptr) {
        run_fast_x4(
            s1,
            [&, l0, stride, iw, iw_dim, kernel4, w_scale, base_val](id_t id0, id_t id1, id_t id2, id_t id3,
                                                                    float out[4]) noexcept {
              const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
              const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
              const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
              const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
              const auto* c0 = reinterpret_cast<const std::uint8_t*>(r0 + sizeof(float));
              const auto* c1 = reinterpret_cast<const std::uint8_t*>(r1 + sizeof(float));
              const auto* c2 = reinterpret_cast<const std::uint8_t*>(r2 + sizeof(float));
              const auto* c3 = reinterpret_cast<const std::uint8_t*>(r3 + sizeof(float));
              std::int32_t dots[4];
              kernel4(iw, c0, c1, c2, c3, iw_dim, dots);
              out[0] = base_val + *reinterpret_cast<const float*>(r0) - 2.0f * (w_scale * static_cast<float>(dots[0]) + scorer.outlier_dot(c0));
              out[1] = base_val + *reinterpret_cast<const float*>(r1) - 2.0f * (w_scale * static_cast<float>(dots[1]) + scorer.outlier_dot(c1));
              out[2] = base_val + *reinterpret_cast<const float*>(r2) - 2.0f * (w_scale * static_cast<float>(dots[2]) + scorer.outlier_dot(c2));
              out[3] = base_val + *reinterpret_cast<const float*>(r3) - 2.0f * (w_scale * static_cast<float>(dots[3]) + scorer.outlier_dot(c3));
            },
            addr);
      } else {
        run_fast(std::false_type{}, s1, addr);
      }
    } else {
      const auto s1 = [&, l0, stride, iw, iw_dim, kernel, w_scale, base_val](id_t id) noexcept {
        const std::byte* rec = l0 + static_cast<std::size_t>(id) * stride;
        const auto* codes = reinterpret_cast<const std::uint8_t*>(rec + sizeof(float));
        const float dot = w_scale * static_cast<float>(kernel(iw, codes, iw_dim)) + scorer.outlier_dot(codes);
        return base_val - dot;
      };
      if (kernel4 != nullptr) {
        run_fast_x4(
            s1,
            [&, l0, stride, iw, iw_dim, kernel4, w_scale, base_val](id_t id0, id_t id1, id_t id2, id_t id3,
                                                                    float out[4]) noexcept {
              const std::byte* r0 = l0 + static_cast<std::size_t>(id0) * stride;
              const std::byte* r1 = l0 + static_cast<std::size_t>(id1) * stride;
              const std::byte* r2 = l0 + static_cast<std::size_t>(id2) * stride;
              const std::byte* r3 = l0 + static_cast<std::size_t>(id3) * stride;
              const auto* c0 = reinterpret_cast<const std::uint8_t*>(r0 + sizeof(float));
              const auto* c1 = reinterpret_cast<const std::uint8_t*>(r1 + sizeof(float));
              const auto* c2 = reinterpret_cast<const std::uint8_t*>(r2 + sizeof(float));
              const auto* c3 = reinterpret_cast<const std::uint8_t*>(r3 + sizeof(float));
              std::int32_t dots[4];
              kernel4(iw, c0, c1, c2, c3, iw_dim, dots);
              out[0] = base_val - (w_scale * static_cast<float>(dots[0]) + scorer.outlier_dot(c0));
              out[1] = base_val - (w_scale * static_cast<float>(dots[1]) + scorer.outlier_dot(c1));
              out[2] = base_val - (w_scale * static_cast<float>(dots[2]) + scorer.outlier_dot(c2));
              out[3] = base_val - (w_scale * static_cast<float>(dots[3]) + scorer.outlier_dot(c3));
            },
            addr);
      } else {
        run_fast(std::false_type{}, s1, addr);
      }
    }
  } else if (trace == nullptr && scorer.is_rbq4()) {
    const std::byte* l0 = level0_.get();
    const std::size_t stride = node_stride_;
    const auto addr = [=](id_t id) noexcept -> const void* { return l0 + static_cast<std::size_t>(id) * stride; };
    const auto s1 = [&](id_t id) noexcept { return scorer(id); };
    if (scorer.can_score4()) {
      run_fast_x4(
          s1,
          [&](id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) noexcept {
            scorer.score4(id0, id1, id2, id3, out);
          },
          addr);
    } else {
      run_fast(std::false_type{}, s1, addr);
    }
  } else {
    bool exact = true;
    const float entry_dist = scorer.bounded(entry, kInfinity, exact);
    ++stats.distance_computations;
    stats.full_distance_computations += exact;
    visited->test_and_set(entry);
    beam.insert(entry_dist, entry);

    std::size_t unchanged = 0;
    while (beam.has_next()) {
      if (use_patience && unchanged >= patience) break;
      const id_t current = beam.next();
      bool improved = false;

      const id_t* links = links_of(current, layer);
      const id_t count = load_link(links[0]);
      ++stats.nodes_expanded;

      std::size_t pending = 0;
      for (id_t i = 0; i < count; ++i) {
        const id_t neighbor = load_link(links[1 + i]);
        if (visited->test_and_set(neighbor)) continue;
        batch[pending++] = neighbor;
        if (pending <= pref_depth) prefetch_lines(scorer.address(neighbor), pref_lines);
      }

      for (std::size_t j = 0; j < pending; ++j) {
        if (pending - j > pref_depth) prefetch_lines(scorer.address(batch[j + pref_depth]), pref_lines);
        const id_t neighbor = batch[j];
        const float d = scorer.bounded(neighbor, beam.bound(), exact);
        ++stats.distance_computations;
        stats.full_distance_computations += exact;
        const std::size_t at = beam.insert(d, neighbor);
        if (trace != nullptr) {
          trace->events.push_back({static_cast<std::uint32_t>(layer), labels_[current], labels_[neighbor], d, at != Beam::kRejected});
        }
        improved |= at < k;
      }
      unchanged = improved ? 0 : unchanged + 1;
    }
  }

  std::vector<Candidate> result(beam.size());
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = {beam[i].distance, beam[i].id()};
  return result;  // closest first
}

std::vector<HnswIndex::Candidate> HnswIndex::search_layer_tombstones(const Scorer& scorer, id_t entry, std::size_t ef,
                                                                     int layer, SearchStats& stats, SearchTrace* trace,
                                                                     std::size_t k, std::size_t patience) const {
  auto visited = visited_pool_->acquire();
  TombstoneBeam beam(ef);
  constexpr float kInfinity = std::numeric_limits<float>::infinity();

  bool exact = true;
  const float entry_dist = scorer.bounded(entry, kInfinity, exact);
  ++stats.distance_computations;
  stats.full_distance_computations += exact;
  visited->test_and_set(entry);
  beam.insert(entry_dist, entry, is_deleted(entry));

  std::size_t unchanged = 0;
  constexpr std::size_t kStackBatch = 128;
  id_t stack_batch[kStackBatch];
  std::vector<id_t> heap_batch;
  id_t* batch = stack_batch;
  if (max_links0_ > kStackBatch) {
    heap_batch.resize(max_links0_);
    batch = heap_batch.data();
  }

  while (beam.has_next()) {
    if (patience > 0 && unchanged >= patience) break;
    const auto [current, current_deleted] = beam.next();
    bool improved = false;

    const id_t* links = links_of(current, layer);
    const id_t count = load_link(links[0]);
    ++stats.nodes_expanded;

    std::size_t pending = 0;
    for (id_t i = 0; i < count; ++i) {
      const id_t neighbor = load_link(links[1 + i]);
      if (visited->test_and_set(neighbor)) continue;
      batch[pending++] = neighbor;
      if (pending <= prefetch_depth_) prefetch_lines(scorer.address(neighbor), prefetch_lines_);
    }

    const std::size_t check_k = patience > 0 ? k : 0;
    std::size_t j = 0;
    if (trace == nullptr && scorer.can_score4()) {
      const bool count_full = scorer.is_fast_full_float();
      for (; j + 4 <= pending; j += 4) {
        if (pending - j > prefetch_depth_) {
          const std::size_t n_pref = std::min<std::size_t>(4, pending - j - prefetch_depth_);
          for (std::size_t p = 0; p < n_pref; ++p) prefetch_lines(scorer.address(batch[j + prefetch_depth_ + p]), prefetch_lines_);
        }
        float ds[4];
        scorer.score4(batch[j], batch[j + 1], batch[j + 2], batch[j + 3], ds);
        stats.distance_computations += 4;
        if (count_full) stats.full_distance_computations += 4;
        for (std::size_t t = 0; t < 4; ++t) {
          const id_t neighbor = batch[j + t];
          const std::size_t at = beam.insert(ds[t], neighbor, is_deleted(neighbor), check_k);
          if (patience > 0 && at < k) improved = true;
        }
      }
    }
    for (; j < pending; ++j) {
      if (pending - j > prefetch_depth_) prefetch_lines(scorer.address(batch[j + prefetch_depth_]), prefetch_lines_);
      const id_t neighbor = batch[j];
      const float d = scorer.bounded(neighbor, beam.bound(), exact);
      ++stats.distance_computations;
      stats.full_distance_computations += exact;
      const std::size_t at = beam.insert(d, neighbor, is_deleted(neighbor), check_k);
      if (trace != nullptr) {
        trace->events.push_back(
            {static_cast<std::uint32_t>(layer), labels_[current], labels_[neighbor], d, at != TombstoneBeam::kRejected});
      }
      if (patience > 0 && at < k) improved = true;
    }
    // Expanding a tombstone only routes through it (it can never improve the answer), so it doesn't
    // count against patience: otherwise a walk through a churned region would stop too soon.
    if (improved) {
      unchanged = 0;
    } else if (!current_deleted) {
      ++unchanged;
    }
  }

  std::vector<Candidate> result;
  result.reserve(beam.live_size());
  for (const auto& item : beam.items()) {
    if (!item.deleted) result.push_back({item.distance, item.id});
  }
  return result;  // closest first
}

std::vector<HnswIndex::Candidate> HnswIndex::search_layer_filtered(const Scorer& scorer, id_t entry, std::size_t ef,
                                                                   const SearchFilter& filter, bool two_hop,
                                                                   SearchStats& stats, SearchTrace* trace) const {
  auto visited = visited_pool_->acquire();
  std::priority_queue<Candidate, std::vector<Candidate>, CloserFirst> candidates;  // closest on top
  std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> best;       // farthest on top
  const bool has_deletions = deleted_count_.load(std::memory_order_relaxed) > 0;
  const auto keepable = [&](id_t id) { return filter.allows(id) && (!has_deletions || !is_deleted(id)); };
  constexpr float kInfinity = std::numeric_limits<float>::infinity();

  bool exact = true;
  const float entry_dist = scorer.bounded(entry, kInfinity, exact);
  ++stats.distance_computations;
  stats.full_distance_computations += exact;
  visited->test_and_set(entry);
  candidates.push({entry_dist, entry});
  if (keepable(entry)) best.push({entry_dist, entry});
  // Payload-aware entry seeding: when shortcut links exist and the global entry isn't allowed,
  // sample a handful of allowed slots so the walk starts inside the allowed connected component.
  if (!payload_edges_.empty() && !filter.allows(entry) && !filter.ids_.empty()) {
    const std::size_t n_ids = filter.ids_.size();
    const std::size_t samples = std::min<std::size_t>(16, n_ids);
    const std::size_t step = std::max<std::size_t>(1, n_ids / samples);
    for (std::size_t s = 0; s < n_ids; s += step) {
      const id_t seed = filter.ids_[s];
      if (!is_ready(seed) || (has_deletions && is_deleted(seed))) continue;
      if (visited->test_and_set(seed)) continue;
      bool seed_exact = true;
      const float sd = scorer.bounded(seed, kInfinity, seed_exact);
      ++stats.distance_computations;
      stats.full_distance_computations += seed_exact;
      candidates.push({sd, seed});
      best.push({sd, seed});
      if (best.size() > ef) best.pop();
    }
  }
  float bound = best.empty() ? kInfinity : best.top().distance;

  // TwoHop gathers up to two lists' worth of allowed nodes per expansion.
  const std::size_t cap = two_hop ? 2 * max_links0_ : max_links0_;
  std::vector<id_t> batch(cap);
  std::vector<id_t> skipped;  // TwoHop: filtered-out neighbors, whose own lists are looked through
  skipped.reserve(max_links0_);

  while (!candidates.empty()) {
    const Candidate current = candidates.top();
    // Unlike the unfiltered walk, the beam must hold ef allowed results before it may stop.
    if (current.distance > bound && best.size() >= ef) break;
    candidates.pop();

    const id_t* links = links_of(current.id, 0);
    const id_t count = load_link(links[0]);
    ++stats.nodes_expanded;

    std::size_t pending = 0;
    skipped.clear();
    for (id_t i = 0; i < count; ++i) {
      const id_t neighbor = load_link(links[1 + i]);
      if (two_hop && !filter.allows(neighbor)) {
        skipped.push_back(neighbor);
        prefetch(links_of(neighbor, 0));
        continue;
      }
      if (visited->test_and_set(neighbor)) continue;
      batch[pending++] = neighbor;
      if (pending <= prefetch_depth_) prefetch_lines(scorer.address(neighbor), prefetch_lines_);
    }
    // Follow payload-aware intra-group shortcut edges directly to allowed neighbors.
    if (!payload_edges_.empty() && current.id + 1 < payload_offsets_.size()) {
      const std::uint32_t p_begin = payload_offsets_[current.id];
      const std::uint32_t p_end = payload_offsets_[current.id + 1];
      for (std::uint32_t p = p_begin; p < p_end && pending < cap; ++p) {
        const id_t neighbor = payload_edges_[p];
        if (!filter.allows(neighbor) || visited->test_and_set(neighbor)) continue;
        batch[pending++] = neighbor;
        if (pending <= prefetch_depth_) prefetch_lines(scorer.address(neighbor), prefetch_lines_);
      }
    }
    // A filtered-out neighbor is never scored, but its neighbors are reachable through it. Without
    // this, a walk restricted to a small allowed set breaks into islands.
    for (std::size_t s = 0; s < skipped.size() && pending < cap; ++s) {
      const id_t via = skipped[s];
      if (visited->test_and_set(via)) continue;  // its list was already looked through
      const id_t* via_links = links_of(via, 0);
      const id_t via_count = load_link(via_links[0]);
      for (id_t i = 0; i < via_count && pending < cap; ++i) {
        const id_t neighbor = load_link(via_links[1 + i]);
        if (!filter.allows(neighbor) || visited->test_and_set(neighbor)) continue;
        batch[pending++] = neighbor;
        if (pending <= prefetch_depth_) prefetch_lines(scorer.address(neighbor), prefetch_lines_);
      }
    }

    for (std::size_t j = 0; j < pending; ++j) {
      if (pending - j > prefetch_depth_) prefetch_lines(scorer.address(batch[j + prefetch_depth_]), prefetch_lines_);
      const id_t neighbor = batch[j];
      const float d = scorer.bounded(neighbor, best.size() < ef ? kInfinity : bound, exact);
      ++stats.distance_computations;
      stats.full_distance_computations += exact;
      const bool accepted = best.size() < ef || d < bound;
      if (trace != nullptr) {
        trace->events.push_back({0, labels_[current.id], labels_[neighbor], d, accepted});
      }
      if (accepted) {
        candidates.push({d, neighbor});
        if (keepable(neighbor)) {
          best.push({d, neighbor});
          if (best.size() > ef) best.pop();
        }
        bound = best.empty() ? kInfinity : best.top().distance;
      }
    }
  }

  std::vector<Candidate> result(best.size());
  for (std::size_t i = result.size(); i-- > 0;) {
    result[i] = best.top();
    best.pop();
  }
  return result;  // closest first
}

std::vector<HnswIndex::Candidate> HnswIndex::scan_allowed(const Scorer& scorer, const SearchFilter& filter,
                                                          std::size_t keep, SearchStats& stats) const {
  const bool has_deletions = deleted_count_.load(std::memory_order_relaxed) > 0;
  std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> best;  // farthest on top
  const std::vector<id_t>& ids = filter.ids_;
  // The allowed slots are sorted, so this mostly streams forward; prefetch a few rows ahead.
  constexpr std::size_t kAhead = 8;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i + kAhead < ids.size()) prefetch(scorer.address(ids[i + kAhead]));
    const id_t id = ids[i];
    if (!is_ready(id) || (has_deletions && is_deleted(id))) continue;
    const float d = scorer(id);
    ++stats.distance_computations;
    if (best.size() < keep) {
      best.push({d, id});
    } else if (d < best.top().distance) {
      best.pop();
      best.push({d, id});
    }
  }
  std::vector<Candidate> result(best.size());
  for (std::size_t i = result.size(); i-- > 0;) {
    result[i] = best.top();
    best.pop();
  }
  return result;  // closest first
}

std::vector<SearchResult> HnswIndex::exact_search(const float* query, std::size_t k, const SearchFilter* filter) const {
  validate_filter(filter);
  if (k == 0) return {};
  if (query == nullptr) throw std::invalid_argument("query vector must be non-null");
  for (std::size_t i = 0; i < params_.dim; ++i) {
    if (!std::isfinite(query[i])) throw std::invalid_argument("query vector contains non-finite value");
  }
  constexpr std::size_t kInlineNorm = 1600;
  float norm_buf[kInlineNorm];
  std::vector<float> normalized;
  if (params_.metric == Metric::Cosine) {
    float* dst = norm_buf;
    if (params_.dim > kInlineNorm) {
      normalized.resize(params_.dim);
      dst = normalized.data();
    }
    std::memcpy(dst, query, params_.dim * sizeof(float));
    normalize(dst, params_.dim);
    query = dst;
  }
  const Scorer scorer(*this, query, /*adc=*/!has_full_vectors());
  const bool has_deletions = deleted_count_.load(std::memory_order_relaxed) > 0;
  std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> best;  // farthest on top
  const auto consider = [&](id_t id) {
    if (!is_ready(id) || (has_deletions && is_deleted(id))) return;
    const float d = scorer(id);
    if (best.size() < k) {
      best.push({d, id});
    } else if (d < best.top().distance) {
      best.pop();
      best.push({d, id});
    }
  };
  if (filter != nullptr) {
    for (const id_t id : filter->ids_) consider(id);
  } else {
    const id_t n = static_cast<id_t>(size());
    for (id_t id = 0; id < n; ++id) consider(id);
  }
  std::vector<SearchResult> results(best.size());
  for (std::size_t i = results.size(); i-- > 0;) {
    results[i] = {labels_[best.top().id], best.top().distance};
    best.pop();
  }
  return results;
}

std::string_view to_string(MissExplanation::Cause cause) noexcept {
  switch (cause) {
    case MissExplanation::Cause::Returned: return "returned";
    case MissExplanation::Cause::NotInIndex: return "not-in-index";
    case MissExplanation::Cause::FilteredOut: return "filtered-out";
    case MissExplanation::Cause::NotNearEnough: return "not-near-enough";
    case MissExplanation::Cause::SearchMissed: return "search-missed";
  }
  return "unknown";
}

MissExplanation HnswIndex::explain(const float* query, std::size_t k, std::uint64_t label,
                                   const SearchOptions& options) const {
  validate_filter(options.filter);
  if (query == nullptr) throw std::invalid_argument("query vector must be non-null");
  for (std::size_t i = 0; i < params_.dim; ++i) {
    if (!std::isfinite(query[i])) throw std::invalid_argument("query vector contains non-finite value");
  }
  using Cause = MissExplanation::Cause;
  MissExplanation out;
  id_t target;
  {
    std::lock_guard lock(label_lock_);
    const auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) return out;  // NotInIndex
    target = it->second;
  }
  while (!is_ready(target)) std::this_thread::yield();
  const SearchFilter* filter = options.filter;
  if (filter != nullptr && !filter->allows(target)) {
    out.cause = Cause::FilteredOut;
    return out;
  }

  // Its exact distance, and how many live (allowed) vectors are strictly closer.
  std::vector<float> normalized;
  const float* q = query;
  if (params_.metric == Metric::Cosine) {
    normalized.assign(query, query + params_.dim);
    normalize(normalized.data(), params_.dim);
    q = normalized.data();
  }
  const Scorer exact(*this, q, /*adc=*/!has_full_vectors());
  out.distance = exact(target);
  const bool has_deletions = deleted_count_.load(std::memory_order_relaxed) > 0;
  std::size_t closer = 0;
  const auto count = [&](id_t id) {
    if (id != target && is_ready(id) && !(has_deletions && is_deleted(id)) && exact(id) < out.distance) ++closer;
  };
  if (filter != nullptr) {
    for (const id_t id : filter->ids_) count(id);
  } else {
    for (id_t id = 0; id < static_cast<id_t>(size()); ++id) count(id);
  }
  out.exact_rank = closer + 1;

  // The search as it ran, traced to see whether the walk ever scored it.
  SearchTrace trace;
  SearchOptions traced = options;
  traced.trace = &trace;
  traced.stats = nullptr;
  const auto results = search(query, k, traced);
  if (!results.empty()) out.kth_distance = results.back().distance;
  const auto found = [&](const std::vector<SearchResult>& r) {
    return std::any_of(r.begin(), r.end(), [&](const SearchResult& hit) { return hit.label == label; });
  };
  if (found(results)) {
    out.cause = Cause::Returned;
    return out;
  }
  if (out.exact_rank > k) {
    out.cause = Cause::NotNearEnough;
    return out;
  }
  out.cause = Cause::SearchMissed;
  out.scored = std::any_of(trace.events.begin(), trace.events.end(), [&](const TraceEvent& e) { return e.to == label; });
  SearchOptions wider = options;
  wider.trace = nullptr;
  wider.stats = nullptr;
  for (std::size_t ef = std::max<std::size_t>(options.ef, k) * 2; ef <= 4096; ef *= 2) {
    wider.ef = ef;
    if (found(search(query, k, wider))) {
      out.ef_needed = ef;
      break;
    }
  }
  return out;
}

FilterStrategy HnswIndex::choose_strategy(const SearchFilter& filter, std::size_t ef) const noexcept {
  const double selectivity = filter.selectivity();
  if (filter.allowed() <= kExactPerEf * ef) return FilterStrategy::Exact;
  if (!payload_edges_.empty() && filter.allowed() > 512 && selectivity < kInlineSelectivity) {
    return FilterStrategy::TwoHop;
  }
  if (selectivity >= kInlineSelectivity) return FilterStrategy::Inline;
  if (selectivity >= kTwoHopMinSelectivity) return FilterStrategy::TwoHop;
  const double inline_cost = kInlineScale * std::pow(static_cast<double>(ef) / selectivity, kInlineExponent);
  return kScanCostRatio * static_cast<double>(filter.allowed()) <= inline_cost ? FilterStrategy::Exact
                                                                               : FilterStrategy::Inline;
}

SearchFilter HnswIndex::filter_from_ids(std::vector<id_t> ids) const {
  SearchFilter filter;
  filter.owner_ = filter_identity_;
  std::sort(ids.begin(), ids.end());  // sequential order for exact scans
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  // A short ACL on a large catalog typically takes the exact scan path.
  // Avoid allocating and clearing a full bitmap (12.5 MB at 100M slots).
  const auto slots = size();
  if (!ids.empty() && (ids.size() > 512 || ids.size() > slots / 128)) {
    filter.bits_.assign((slots + 63) / 64, 0);
    for (const id_t id : ids) filter.bits_[id >> 6] |= std::uint64_t{1} << (id & 63);
  }
  filter.ids_ = std::move(ids);
  filter.universe_ = live_count();
  return filter;
}

SearchFilter HnswIndex::make_filter(const std::function<bool(std::uint64_t label)>& allow) const {
  std::vector<id_t> ids;
  const id_t n = static_cast<id_t>(size());
  for (id_t id = 0; id < n; ++id) {
    if (is_ready(id) && !is_deleted(id) && allow(labels_[id])) ids.push_back(id);
  }
  return filter_from_ids(std::move(ids));
}

SearchFilter HnswIndex::make_filter(const std::uint64_t* labels, std::size_t count) const {
  if (count && !labels) throw std::invalid_argument("missing filter labels");
  std::vector<id_t> ids;
  ids.reserve(count);
  {
    std::lock_guard lock(label_lock_);
    for (std::size_t i = 0; i < count; ++i) {
      const auto it = label_to_id_.find(labels[i]);
      if (it != label_to_id_.end()) ids.push_back(it->second);  // removed labels are not in the map
    }
  }
  return filter_from_ids(std::move(ids));
}

std::vector<HnswIndex::Candidate> HnswIndex::select_neighbors(std::vector<Candidate> candidates,
                                                              std::size_t max_count) const {
  if (candidates.size() <= max_count) return candidates;
  const auto closer = [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; };
  if (!std::is_sorted(candidates.begin(), candidates.end(), closer)) {
    std::sort(candidates.begin(), candidates.end(), closer);
  }

  std::vector<Candidate> kept;
  std::vector<Candidate> pruned;
  kept.reserve(max_count);
  // Each kept node is compared with every later candidate, so it is folded once when kept.
  thread_local std::vector<float> folded_weights;
  thread_local std::vector<FoldedNode> folded;
  folded_weights.resize(folds_pairs() ? max_count * code_dim() : 0);
  folded.clear();
  for (const Candidate& candidate : candidates) {
    bool diverse = true;
    for (const FoldedNode& k : folded) {
      if (pair_distance(k, candidate.id) < candidate.distance) {
        diverse = false;
        break;
      }
    }
    if (diverse) {
      kept.push_back(candidate);
      folded.push_back(fold_node(candidate.id, folded_weights.empty() ? nullptr : folded_weights.data() + (kept.size() - 1) * code_dim()));
      if (kept.size() == max_count) break;
    } else if (params_.fill_links) {
      pruned.push_back(candidate);
    }
  }
  for (std::size_t i = 0; i < pruned.size() && kept.size() < max_count; ++i) kept.push_back(pruned[i]);
  return kept;
}

void HnswIndex::connect(id_t id, const std::vector<Candidate>& neighbors, int layer) {
  const std::size_t capacity = max_links(layer);

  // Forward links. Another thread may already have linked itself to this node on this layer
  // (it can reach us from a layer above), so merge with what is there instead of overwriting.
  thread_local std::vector<id_t> existing;
  thread_local std::vector<Candidate> pool;
  {
    std::lock_guard lock(node_lock(id));
    copy_links(id, layer, existing);
    std::vector<Candidate> merged = neighbors;
    thread_local std::vector<float> weights;
    if (!existing.empty() && folds_pairs()) weights.resize(code_dim());
    const FoldedNode node = existing.empty() ? FoldedNode{id} : fold_node(id, folds_pairs() ? weights.data() : nullptr);
    for (const id_t e : existing) {
      const bool duplicate = std::any_of(merged.begin(), merged.end(), [&](const Candidate& c) { return c.id == e; });
      if (!duplicate) merged.push_back({pair_distance(node, e), e});
    }
    write_links(id, layer, select_neighbors(std::move(merged), capacity));
  }

  // Reverse links, one neighbor lock at a time.
  for (const Candidate& neighbor : neighbors) {
    std::lock_guard lock(node_lock(neighbor.id));
    copy_links(neighbor.id, layer, existing);
    if (std::find(existing.begin(), existing.end(), id) != existing.end()) continue;  // refine_links revisits
    if (existing.size() < capacity) {
      id_t* links = links_of(neighbor.id, layer);
      store_link(links[1 + existing.size()], id);
      store_link(links[0], static_cast<id_t>(existing.size() + 1));
      continue;
    }
    // The neighbor is full: re-run the heuristic over its current links plus the new node.
    pool.clear();
    pool.reserve(existing.size() + 1);
    pool.push_back({neighbor.distance, id});
    thread_local std::vector<float> weights;
    if (folds_pairs()) weights.resize(code_dim());
    const FoldedNode full = fold_node(neighbor.id, folds_pairs() ? weights.data() : nullptr);
    for (const id_t e : existing) pool.push_back({pair_distance(full, e), e});
    write_links(neighbor.id, layer, select_neighbors(pool, capacity));
  }
}

void HnswIndex::add_extra_backlinks(id_t id, const std::vector<Candidate>& candidates,
                                    const std::vector<Candidate>& chosen) {
  // Old nodes keep receiving links from later arrivals; a new node has had none. Stand in for them:
  // ask the closest construction candidates the node did not choose to link to it. A full candidate
  // gives up its farthest link. Candidates come closest first.
  const std::size_t capacity = max_links(0);
  thread_local std::vector<id_t> existing;
  thread_local std::vector<Candidate> list;
  std::size_t given = 0;
  for (const Candidate& candidate : candidates) {
    if (given == params_.extra_backlinks) break;
    if (std::any_of(chosen.begin(), chosen.end(), [&](const Candidate& c) { return c.id == candidate.id; })) continue;
    std::lock_guard lock(node_lock(candidate.id));
    copy_links(candidate.id, 0, existing);
    if (std::find(existing.begin(), existing.end(), id) != existing.end()) continue;
    if (existing.size() < capacity) {
      id_t* links = links_of(candidate.id, 0);
      store_link(links[1 + existing.size()], id);
      store_link(links[0], static_cast<id_t>(existing.size() + 1));
      ++given;
      continue;
    }
    list.clear();
    list.reserve(existing.size());
    thread_local std::vector<float> weights;
    if (folds_pairs()) weights.resize(code_dim());
    const FoldedNode full = fold_node(candidate.id, folds_pairs() ? weights.data() : nullptr);
    for (const id_t e : existing) list.push_back({pair_distance(full, e), e});
    auto farthest = std::max_element(list.begin(), list.end(),
                                     [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
    *farthest = {candidate.distance, id};
    write_links(candidate.id, 0, list);
    ++given;
  }
}

void HnswIndex::add(std::uint64_t label, const float* vector) {
  if (!trained()) throw std::logic_error("a quantized index must be trained before add()");
  // A NaN or an infinity has no distance order to anything: refused before it can join the graph.
  for (std::size_t d = 0; d < params_.dim; ++d) {
    if (!std::isfinite(vector[d])) throw std::invalid_argument("vector for label " + std::to_string(label) + " is not finite");
  }
  id_t id;
  {
    std::lock_guard lock(label_lock_);
    if (label_to_id_.contains(label)) throw std::invalid_argument("duplicate label " + std::to_string(label));
    const std::size_t count = count_.load(std::memory_order_relaxed);
    if (count >= params_.max_elements) throw std::length_error("index is full");
    id = static_cast<id_t>(count);
    count_.store(count + 1, std::memory_order_release);
    label_to_id_.emplace(label, id);
  }

  // Everything below is written before the node becomes reachable. Other threads only reach it
  // through a neighbor list slot, published with a release store (see load_link / store_link).
  constexpr std::size_t kInlineNorm = 1600;
  float norm_buf[kInlineNorm];
  std::vector<float> normalized;
  if (params_.metric == Metric::Cosine) {
    float* dst = norm_buf;
    if (params_.dim > kInlineNorm) {
      normalized.resize(params_.dim);
      dst = normalized.data();
    }
    std::memcpy(dst, vector, params_.dim * sizeof(float));
    normalize(dst, params_.dim);
    vector = dst;
  }
  if (rabitq()) {
    thread_local std::vector<float> rbq_scratch;
    rbq_scratch.resize(rbq_padded_);
    if (four_bit()) {
      thread_local std::vector<std::uint8_t> rbq_u8;
      rbq_u8.resize(rbq_padded_);
      auto* factors = reinterpret_cast<rabitq::Factors4*>(record(id));
      auto* codes = reinterpret_cast<std::uint8_t*>(record(id) + sizeof(rabitq::Factors4));
      rabitq::encode4(vector, params_.dim, rbq_center_.data(), rbq_signs_.data(), rbq_padded_, codes, *factors,
                      rbq_scratch.data(), rbq_u8.data());
    } else {
      auto* factors = reinterpret_cast<rabitq::Factors*>(record(id));
      auto* bits = reinterpret_cast<std::uint64_t*>(record(id) + sizeof(rabitq::Factors));
      rabitq::encode(vector, params_.dim, rbq_center_.data(), rbq_signs_.data(), rbq_padded_, bits, *factors,
                     rbq_scratch.data());
    }
    if (full_) {
      std::memcpy(full_.get() + static_cast<std::size_t>(id) * params_.dim, vector, params_.dim * sizeof(float));
    }
  } else if (sq8()) {
    auto* codes = reinterpret_cast<std::uint8_t*>(record(id) + sizeof(float));
    encode(vector, codes, reinterpret_cast<float*>(record(id)));
    if (half_) {
      float_to_half_(vector, half_.get() + static_cast<std::size_t>(id) * params_.dim, params_.dim);
    } else if (full_) {
      std::memcpy(full_.get() + static_cast<std::size_t>(id) * params_.dim, vector, params_.dim * sizeof(float));
    }
  } else {
    std::memcpy(record(id), vector, params_.dim * sizeof(float));
  }
  labels_[id] = label;
  const int level = random_level();
  levels_[id] = static_cast<std::int8_t>(level);
  if (level > 0) upper_links_[id] = std::make_unique<id_t[]>(static_cast<std::size_t>(level) * (1 + params_.M));
  // Mark the slot initialized before publishing it to exact_search(), get_vector() or the graph.
  platform::store_release(ready_[id], std::uint8_t{1});

  std::uint64_t entry = entry_.load(std::memory_order_acquire);
  if (entry == kEmpty) {
    std::lock_guard lock(entry_lock_);
    entry = entry_.load(std::memory_order_acquire);
    if (entry == kEmpty) {
      entry_.store(pack_entry(id, level), std::memory_order_release);
      return;
    }
  }

  // Build with exact distances whenever full-precision vectors exist: a better graph costs
  // nothing at query time.
  const Scorer scorer(*this, vector, /*adc=*/!has_full_vectors() || params_.fast_build);
  id_t entry_point = static_cast<id_t>(entry & 0xffffffffu);
  const int top_level = static_cast<int>(entry >> 32) - 1;
  SearchStats unused;
  if (level < top_level) entry_point = greedy_descend(scorer, entry_point, top_level, level, unused, nullptr);

  const int max_connect = std::min(level, top_level);
  if (max_connect == 0) {
    std::vector<Candidate> candidates =
        search_layer(scorer, entry_point, params_.ef_construction, 0, unused, nullptr);
    std::erase_if(candidates, [id](const Candidate& c) { return c.id == id; });
    if (candidates.empty() && deleted_count_.load(std::memory_order_relaxed) > 0) {
      candidates = search_layer(scorer, entry_point, params_.ef_construction, 0, unused, nullptr, true);
      std::erase_if(candidates, [id](const Candidate& c) { return c.id == id; });
    }
    if (!candidates.empty()) {
      if (params_.extra_backlinks > 0) {
        const std::vector<Candidate> chosen = select_neighbors(candidates, params_.M);
        connect(id, chosen, 0);
        add_extra_backlinks(id, candidates, chosen);
      } else {
        connect(id, select_neighbors(std::move(candidates), params_.M), 0);
      }
    }
  } else {
    // Find neighbors top-down, then connect bottom-up (layer 0 first) so a concurrent reader
    // descending upper layers can never reach `id` at layer 0 while its layer-0 links are empty.
    std::vector<std::vector<Candidate>> layer_chosen(static_cast<std::size_t>(max_connect) + 1);
    std::vector<Candidate> layer0_candidates;
    for (int layer = max_connect; layer >= 0; --layer) {
      std::vector<Candidate> candidates =
          search_layer(scorer, entry_point, params_.ef_construction, layer, unused, nullptr);
      std::erase_if(candidates, [id](const Candidate& c) { return c.id == id; });
      if (candidates.empty() && deleted_count_.load(std::memory_order_relaxed) > 0) {
        candidates = search_layer(scorer, entry_point, params_.ef_construction, layer, unused, nullptr, true);
        std::erase_if(candidates, [id](const Candidate& c) { return c.id == id; });
      }
      if (candidates.empty()) continue;
      entry_point = candidates.front().id;
      if (layer == 0 && params_.extra_backlinks > 0) {
        layer_chosen[0] = select_neighbors(candidates, params_.M);
        layer0_candidates = std::move(candidates);
      } else {
        layer_chosen[static_cast<std::size_t>(layer)] = select_neighbors(std::move(candidates), params_.M);
      }
    }
    for (int layer = 0; layer <= max_connect; ++layer) {
      const auto& chosen = layer_chosen[static_cast<std::size_t>(layer)];
      if (chosen.empty()) continue;
      connect(id, chosen, layer);
      if (layer == 0 && params_.extra_backlinks > 0) {
        add_extra_backlinks(id, layer0_candidates, chosen);
      }
    }
  }

  if (level > top_level) {
    std::lock_guard lock(entry_lock_);
    if (level > max_level()) entry_.store(pack_entry(id, level), std::memory_order_release);
  }
}

void HnswIndex::reserve(std::size_t max_elements) {
  if (max_elements <= params_.max_elements) return;
  if (max_elements >= Beam::kExpandedBit) throw std::invalid_argument("max_elements must fit in 31-bit node ids");
  const std::size_t used = size();
  // Each block is allocated zeroed (an unused node has no links) and the used part copied over.
  std::unique_ptr<std::byte[], AlignedFree> level0(static_cast<std::byte*>(allocate_block(node_stride_ * max_elements)));
  std::memcpy(level0.get(), level0_.get(), node_stride_ * used);
  level0_ = std::move(level0);
  if (full_) {
    std::unique_ptr<float[], AlignedFree> full(static_cast<float*>(allocate_block(max_elements * params_.dim * sizeof(float))));
    std::memcpy(full.get(), full_.get(), used * params_.dim * sizeof(float));
    full_ = std::move(full);
  }
  if (half_) {
    std::unique_ptr<std::uint16_t[], AlignedFree> half(
        static_cast<std::uint16_t*>(allocate_block(max_elements * params_.dim * sizeof(std::uint16_t))));
    std::memcpy(half.get(), half_.get(), used * params_.dim * sizeof(std::uint16_t));
    half_ = std::move(half);
  }
  upper_links_.resize(max_elements);
  levels_.resize(max_elements, 0);
  labels_.resize(max_elements, 0);
  auto deleted = std::make_unique<std::uint8_t[]>(max_elements);
  std::memcpy(deleted.get(), deleted_.get(), used);
  deleted_ = std::move(deleted);
  auto ready = std::make_unique<std::uint8_t[]>(max_elements);
  std::memcpy(ready.get(), ready_.get(), used);
  ready_ = std::move(ready);
  visited_pool_ = std::make_unique<detail::VisitedPool>(max_elements);
  label_to_id_.reserve(max_elements);
  params_.max_elements = max_elements;
}

bool HnswIndex::remove(std::uint64_t label) {
  id_t id;
  {
    std::lock_guard lock(label_lock_);
    const auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) return false;
    id = it->second;
    label_to_id_.erase(it);
  }
  platform::store_release(deleted_[id], std::uint8_t{1});
  deleted_count_.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

std::size_t HnswIndex::search_core(const float* query, std::size_t k, const SearchOptions& options,
                                   std::vector<Candidate>& candidates) const {
  candidates.clear();
  validate_filter(options.filter);
  if (k == 0) return 0;
  if (query == nullptr) throw std::invalid_argument("query vector must be non-null");
  for (std::size_t i = 0; i < params_.dim; ++i) {
    if (!std::isfinite(query[i])) throw std::invalid_argument("query vector contains non-finite value");
  }
  const std::uint64_t entry = entry_.load(std::memory_order_acquire);
  if (entry == kEmpty) return 0;

  constexpr std::size_t kInlineNorm = 1600;
  float norm_buf[kInlineNorm];
  std::vector<float> normalized;
  if (params_.metric == Metric::Cosine) {
    float* dst = norm_buf;
    if (params_.dim > kInlineNorm) {
      normalized.resize(params_.dim);
      dst = normalized.data();
    }
    std::memcpy(dst, query, params_.dim * sizeof(float));
    normalize(dst, params_.dim);
    query = dst;
  }

  const id_t entry_point = static_cast<id_t>(entry & 0xffffffffu);
  const int top_level = static_cast<int>(entry >> 32) - 1;
  SearchTrace* trace = options.trace;
  if (trace != nullptr) {
    trace->entry_label = labels_[entry_point];
    trace->entry_layer = static_cast<std::uint32_t>(top_level);
    trace->events.clear();
  }

  SearchStats stats;
  Scorer scorer(*this, query, /*adc=*/quantized() && !walk_full_);
  // Zero-sample online distribution-shift detection: when walking on principal directions with full
  // vectors available, check how much of the query's squared norm lies inside the learned subspace
  // (reusing the projection already computed by Scorer with zero extra matrix-vector work).
  // Orthogonal / cross-modal queries lose nearly all energy in the data basis and automatically
  // fall back to exact full-dimension traversal for this query.
  if (options.auto_shift_fallback && scorer.projected_norm_sq() >= 0.0f &&
      params_.nav_dim < params_.dim && has_full_vectors()) {
    const float q_norm_sq = (params_.metric == Metric::Cosine) ? 1.0f : (1.0f - dot_(query, query, params_.dim));
    if (q_norm_sq > 1e-12f) {
      const float energy_ratio = scorer.projected_norm_sq() / q_norm_sq;
      const float baseline = profile_.nav_variance > 0.0f ? profile_.nav_variance : 0.80f;
      const float threshold = std::max(0.25f, 0.40f * baseline);
      if (energy_ratio < threshold) {
        scorer.fallback_to_exact();
        stats.shift_fallback = true;
      }
    }
  }
  const std::size_t ef = std::max(options.ef, k);
  bool scanned_exact = false;
  if (options.filter == nullptr) {
    const id_t start = greedy_descend(scorer, entry_point, top_level, 0, stats, trace);
    candidates = search_layer(scorer, start, ef, 0, stats, trace, false, k, options.patience);
  } else {
    const SearchFilter& filter = *options.filter;
    FilterStrategy strategy =
        options.strategy == FilterStrategy::Auto ? choose_strategy(filter, ef) : options.strategy;
    if (strategy != FilterStrategy::Exact) {
      const id_t start = greedy_descend(scorer, entry_point, top_level, 0, stats, trace);
      candidates = search_layer_filtered(scorer, start, ef, filter, strategy == FilterStrategy::TwoHop, stats, trace);
      // A walk can strand in a region with too few allowed nodes; Auto then answers exactly.
      if (options.strategy == FilterStrategy::Auto && candidates.size() < std::min(k, filter.allowed())) {
        strategy = FilterStrategy::Exact;
      }
    }
    // Exact scans score full-precision vectors directly when kept, so Exact is truly exact even
    // on principal-direction or 4-bit quantized indexes.
    if (strategy == FilterStrategy::Exact) {
      if (quantized() && has_full_vectors()) {
        const Scorer exact_scorer(*this, query, /*adc=*/false);
        candidates = scan_allowed(exact_scorer, filter, k, stats);
        stats.full_distance_computations += filter.allowed();
        scanned_exact = true;
      } else {
        candidates = scan_allowed(scorer, filter, k, stats);
      }
    }
    stats.strategy = strategy;
  }

  // Quantized: the beam ran on approximate distances; re-score the best candidates exactly.
  // (RaBitQ's beam and full-vector exact scans already hold exact distances.)
  const bool beam_exact = scorer.bounded_mode() || scanned_exact || stats.shift_fallback;
  if (quantized() && (full_ || half_) && !candidates.empty() && !beam_exact) {
    const std::size_t default_rerank =
        (four_bit() || params_.nav_dim > 0) ? std::max<std::size_t>(4 * k, 64) : 2 * k;
    std::size_t rerank = options.rerank == 0 ? default_rerank : std::max(options.rerank, k);
    if (options.rerank_z > 0.0f) rerank = std::max(rerank, options.ef);   // the early stop ends it sooner
    rerank = std::min(rerank, candidates.size());
    const std::size_t full_bytes = params_.dim * (half_ ? sizeof(std::uint16_t) : sizeof(float));
    const std::size_t rerank_lines = std::clamp<std::size_t>((full_bytes + 63) / 64, 1, 4);
    constexpr std::size_t kPrefetchAhead = 4;
    const bool use_x4 = has_full_x4();
    if (options.rerank_z > 0.0f && rerank > k + kRerankBlock) {
      // In blocks, stopping when the rest can't reach the top k: the gap between estimated and exact
      // distances, learned from this query's own candidates, says where the next one would land.
      // A max-heap tracks the k-th best distance in O(log k) with zero allocation for k <= 256.
      double gap = 0.0;
      double gap_sq = 0.0;
      constexpr std::size_t kInlineBest = 256;
      float best_buf[kInlineBest];
      std::vector<float> best_heap;
      float* best_ptr = best_buf;
      if (k > kInlineBest) {
        best_heap.resize(k);
        best_ptr = best_heap.data();
      }
      std::size_t best_size = 0;
      std::size_t scored = 0;
      const auto accept_rerank = [&](std::size_t idx, float d) {
        const float estimate = candidates[idx].distance;
        candidates[idx].distance = d;
        const double g = static_cast<double>(d) - estimate;
        gap += g;
        gap_sq += g * g;
        if (best_size < k) {
          best_ptr[best_size++] = d;
          if (best_size == k) std::make_heap(best_ptr, best_ptr + best_size);
        } else if (d < best_ptr[0]) {
          std::pop_heap(best_ptr, best_ptr + best_size);
          best_ptr[best_size - 1] = d;
          std::push_heap(best_ptr, best_ptr + best_size);
        }
      };
      while (scored < rerank) {
        const std::size_t end = std::min(rerank, scored + kRerankBlock);
        const std::size_t prime = std::min(end, scored + kPrefetchAhead);
        for (std::size_t i = scored; i < prime; ++i) prefetch_lines(full_address(candidates[i].id), rerank_lines);
        std::size_t i = scored;
        if (use_x4) {
          for (; i + 4 <= end; i += 4) {
            const std::size_t pref_end = std::min(end, i + kPrefetchAhead + 4);
            for (std::size_t p = i + kPrefetchAhead; p < pref_end; ++p) {
              prefetch_lines(full_address(candidates[p].id), rerank_lines);
            }
            float ds[4];
            full_distance_x4(query, candidates[i].id, candidates[i + 1].id, candidates[i + 2].id, candidates[i + 3].id, ds);
            for (std::size_t t = 0; t < 4; ++t) accept_rerank(i + t, ds[t]);
          }
        }
        for (; i < end; ++i) {
          if (i + kPrefetchAhead < end) prefetch_lines(full_address(candidates[i + kPrefetchAhead].id), rerank_lines);
          accept_rerank(i, full_distance(query, candidates[i].id));
        }
        scored = end;
        if (scored >= rerank || best_size < k) continue;
        const double n = static_cast<double>(scored);
        const double mean = gap / n;
        const double spread = std::sqrt(std::max(0.0, gap_sq / n - mean * mean));
        if (candidates[scored].distance + mean - options.rerank_z * spread > best_ptr[0]) break;
      }
      rerank = scored;
    } else {
      const std::size_t prime = std::min(rerank, kPrefetchAhead);
      for (std::size_t i = 0; i < prime; ++i) prefetch_lines(full_address(candidates[i].id), rerank_lines);
      std::size_t i = 0;
      if (use_x4) {
        for (; i + 4 <= rerank; i += 4) {
          const std::size_t pref_end = std::min(rerank, i + kPrefetchAhead + 4);
          for (std::size_t p = i + kPrefetchAhead; p < pref_end; ++p) {
            prefetch_lines(full_address(candidates[p].id), rerank_lines);
          }
          float ds[4];
          full_distance_x4(query, candidates[i].id, candidates[i + 1].id, candidates[i + 2].id, candidates[i + 3].id, ds);
          candidates[i].distance = ds[0];
          candidates[i + 1].distance = ds[1];
          candidates[i + 2].distance = ds[2];
          candidates[i + 3].distance = ds[3];
        }
      }
      for (; i < rerank; ++i) {
        if (i + kPrefetchAhead < rerank) prefetch_lines(full_address(candidates[i + kPrefetchAhead].id), rerank_lines);
        candidates[i].distance = full_distance(query, candidates[i].id);
      }
    }
    stats.distance_computations += rerank;
    stats.full_distance_computations += rerank;
    const std::size_t keep = std::min(k, rerank);
    std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(keep),
                      candidates.begin() + static_cast<std::ptrdiff_t>(rerank),
                      [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
  }

  if (options.stats != nullptr) *options.stats = stats;
  return std::min(k, candidates.size());
}

std::size_t HnswIndex::search_into(const float* query, std::size_t k, std::uint64_t* out_labels, float* out_distances,
                                   const SearchOptions& options) const {
  thread_local std::vector<Candidate> candidates;
  const std::size_t count = search_core(query, k, options, candidates);
  for (std::size_t i = 0; i < count; ++i) {
    out_labels[i] = labels_[candidates[i].id];
    out_distances[i] = candidates[i].distance;
  }
  return count;
}

std::vector<SearchResult> HnswIndex::search(const float* query, std::size_t k, const SearchOptions& options) const {
  thread_local std::vector<Candidate> candidates;
  const std::size_t count = search_core(query, k, options, candidates);
  std::vector<SearchResult> results;
  results.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    results.push_back({labels_[candidates[i].id], candidates[i].distance});
  }
  return results;
}

std::unique_ptr<HnswIndex> HnswIndex::compacted(std::size_t threads, bool shrink_capacity) const {
  auto parameters = params_;
  if (shrink_capacity) parameters.max_elements = std::max<std::size_t>(1, live_count());
  // 4-bit SQ8 indexes build their graph on 8-bit codes (using folded-node pruning) and switch to 4 bits afterward.
  const bool build_on_8bit = sq8() && four_bit() && has_full_vectors();
  if (build_on_8bit) parameters.code_bits = 8;
  auto out = std::make_unique<HnswIndex>(parameters);
  out->sq8_min_ = sq8_min_;
  out->sq8_scale_ = sq8_scale_;
  if (build_on_8bit) {
    for (float& s : out->sq8_scale_) s *= 15.0f / 255.0f;
  }
  out->nav_basis_ = nav_basis_;
  out->prepare_query_projection();
  out->rbq_center_ = rbq_center_;
  out->rbq_signs_ = rbq_signs_;
  std::vector<id_t> live;
  live.reserve(live_count());
  for (id_t id = 0; id < size(); ++id) {
    if (!is_deleted(id)) live.push_back(id);
  }
  parallel_for(0, live.size(), threads, [&](std::size_t i) {
    const id_t id = live[i];
    if (has_full_vectors()) {
      thread_local std::vector<float> scratch;
      out->add(labels_[id], full_floats(id, scratch));
    } else {
      std::vector<float> v(params_.dim);
      decode(id, v.data());
      out->add(labels_[id], v.data());
    }
  });
  // The same configuration: the build passes the profile records, its settings and prefetching.
  if (profile_.refined) {
    const bool half = params_.nav_dim == 0 || four_bit();
    const std::size_t refine_ef =
        half ? std::max<std::size_t>(params_.ef_construction / 2, 2 * params_.M) : params_.ef_construction;
    out->refine_links(threads, refine_ef);
  }
  if (profile_.filled) out->fill_free_links(threads);
  if (build_on_8bit) out->set_code_bits(4, threads);
  out->profile_ = profile_;
  out->refined_slots_ = out->size();
  out->set_prefetch(prefetch_depth_, prefetch_lines_);
  return out;
}

std::size_t HnswIndex::refine_links(std::size_t threads, std::size_t ef, bool exact, std::size_t first,
                                     bool around, std::size_t limit) {
  if (ef == 0) ef = params_.ef_construction;
  const std::uint64_t entry = entry_.load(std::memory_order_acquire);
  if (entry == kEmpty) return 0;
  const std::size_t total = size();
  first = std::min(first, total);
  const std::size_t n = limit ? first + std::min(limit, total - first) : total;
  // The nodes to refine: those from `first` on, then (around) the older nodes they link to, marked
  // from the links as they stand before the pass.
  std::vector<id_t> ids;
  ids.reserve(n - first);
  for (std::size_t i = first; i < n; ++i) {
    if (!is_deleted(static_cast<id_t>(i))) ids.push_back(static_cast<id_t>(i));
  }
  if (around && first > 0) {
    std::vector<char> marked(first, 0);
    std::vector<id_t> links;
    for (std::size_t i = first; i < n; ++i) {
      copy_links(static_cast<id_t>(i), 0, links);
      for (const id_t l : links) {
        if (l < first) marked[l] = 1;
      }
    }
    for (std::size_t i = 0; i < first; ++i) {
      if (marked[i] && !is_deleted(static_cast<id_t>(i))) ids.push_back(static_cast<id_t>(i));
    }
  }
  build_exact_ = exact;
  const int top_level = static_cast<int>(entry >> 32) - 1;
  parallel_for(0, ids.size(), threads, [&](std::size_t i) {
    const id_t id = ids[i];
    thread_local std::vector<float> vector;
    const float* v = nullptr;
    if (has_full_vectors()) {
      v = full_floats(id, vector);
    } else {
      vector.resize(params_.dim);
      decode(id, vector.data());
      v = vector.data();
    }
    const Scorer scorer(*this, v, /*adc=*/!has_full_vectors() || (params_.fast_build && !exact));
    SearchStats unused;
    // Start directly at `id` when it already has layer-0 links: skips upper-layer descent and
    // launches the beam in `id`'s exact local Voronoi neighborhood.
    id_t from = id;
    if (load_link(links_of(id, 0)[0]) == 0) {
      from = static_cast<id_t>(entry & 0xffffffffu);
      if (top_level > 0) from = greedy_descend(scorer, from, top_level, 0, unused, nullptr);
    }
    std::vector<Candidate> candidates = search_layer(scorer, from, ef, 0, unused, nullptr);
    std::erase_if(candidates, [id](const Candidate& c) { return c.id == id; });
    if (!candidates.empty()) connect(id, select_neighbors(std::move(candidates), max_links0_), 0);
  });
  build_exact_ = false;
  const auto cursor = std::max<std::uint64_t>(refined_slots_, growth_base());
  if (first <= cursor && n >= cursor) {
    refined_slots_ = n;
    growth_pending_ = n < total;
  }
  return ids.size();
}

std::size_t HnswIndex::growth_tail(double threshold) const {
  if (!std::isfinite(threshold) || threshold < 0) {
    throw std::invalid_argument("growth_threshold must be finite and non-negative");
  }
  const std::size_t n = size();
  // From the built size (growth_base: calibrated_size until a recalibration moves it), or the last pass.
  const auto first = std::max<std::uint64_t>(growth_base(), refined_slots_);
  if (first >= n || (first == 0 && threshold > 0)) return 0;
  if (!growth_pending_ && static_cast<double>(n - first) < threshold * static_cast<double>(first)) return 0;
  return n - static_cast<std::size_t>(first);
}

std::size_t HnswIndex::refine_growth(double threshold, std::size_t threads, std::size_t max_nodes) {
  const std::size_t tail = growth_tail(threshold);
  if (tail == 0) return 0;
  const std::size_t first = size() - tail;
  return refine_links(threads, 0, false, first, first > 0 && !max_nodes, max_nodes);
}

std::size_t HnswIndex::fill_free_links(std::size_t threads) {
  const bool use_full = has_full_vectors() && (!params_.fast_build || build_exact_ || params_.nav_dim == 0);
  const bool use_full_x4 = use_full && (half_ ? (dist_half_x4_ != nullptr) : (dist_x4_ != nullptr));
  std::atomic<std::size_t> added{0};
  parallel_for(0, size(), threads, [&](std::size_t i) {
    const auto id = static_cast<id_t>(i);
    if (is_deleted(id)) return;
    thread_local std::vector<id_t> links;
    thread_local std::vector<id_t> hop;
    thread_local std::vector<id_t> pool;
    thread_local std::vector<id_t> filtered;
    thread_local std::vector<Candidate> scored;
    copy_links(id, 0, links);
    const std::size_t orig_count = links.size();
    if (orig_count >= max_links0_) return;
    pool.clear();
    for (const id_t neighbor : links) {
      copy_links(neighbor, 0, hop);
      pool.insert(pool.end(), hop.begin(), hop.end());
    }
    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
    // Linear two-pointer exclusion of existing links (O(|pool| + |links|) instead of O(|pool| * |links|)).
    std::sort(links.begin(), links.end());
    filtered.clear();
    filtered.reserve(pool.size());
    std::size_t li = 0;
    for (const id_t other : pool) {
      while (li < links.size() && links[li] < other) ++li;
      if (li < links.size() && links[li] == other) continue;
      if (other == id || is_deleted(other)) continue;
      filtered.push_back(other);
    }
    scored.clear();
    scored.reserve(filtered.size());
    if (use_full) {
      thread_local std::vector<float> anchor_buf;
      const float* anchor = full_floats(id, anchor_buf);
      std::size_t k = 0;
      if (use_full_x4) {
        float ds[4];
        for (; k + 4 <= filtered.size(); k += 4) {
          full_distance_x4(anchor, filtered[k], filtered[k + 1], filtered[k + 2], filtered[k + 3], ds);
          scored.push_back({ds[0], filtered[k]});
          scored.push_back({ds[1], filtered[k + 1]});
          scored.push_back({ds[2], filtered[k + 2]});
          scored.push_back({ds[3], filtered[k + 3]});
        }
      }
      for (; k < filtered.size(); ++k) {
        scored.push_back({full_distance(anchor, filtered[k]), filtered[k]});
      }
    } else {
      thread_local std::vector<float> anchor_buf;
      const float* anchor = nullptr;
      if (has_full_vectors()) {
        anchor = full_floats(id, anchor_buf);
      } else {
        anchor_buf.resize(params_.dim);
        decode(id, anchor_buf.data());
        anchor = anchor_buf.data();
      }
      const Scorer scorer(*this, anchor, /*adc=*/true);
      std::size_t k = 0;
      if (scorer.can_score4()) {
        float ds[4];
        for (; k + 4 <= filtered.size(); k += 4) {
          if (k + 8 <= filtered.size()) {
            prefetch(scorer.address(filtered[k + 4]));
            prefetch(scorer.address(filtered[k + 5]));
            prefetch(scorer.address(filtered[k + 6]));
            prefetch(scorer.address(filtered[k + 7]));
          }
          scorer.score4(filtered[k], filtered[k + 1], filtered[k + 2], filtered[k + 3], ds);
          scored.push_back({ds[0], filtered[k]});
          scored.push_back({ds[1], filtered[k + 1]});
          scored.push_back({ds[2], filtered[k + 2]});
          scored.push_back({ds[3], filtered[k + 3]});
        }
      }
      for (; k < filtered.size(); ++k) {
        scored.push_back({scorer(filtered[k]), filtered[k]});
      }
    }
    const std::size_t free_slots = std::min(max_links0_ - orig_count, scored.size());
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(free_slots), scored.end(),
                      [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
    // Appended behind the existing links, so readers always see a valid list.
    id_t* slots = links_of(id, 0);
    for (std::size_t j = 0; j < free_slots; ++j) store_link(slots[1 + orig_count + j], scored[j].id);
    store_link(slots[0], static_cast<id_t>(orig_count + free_slots));
    added += free_slots;
  });
  return added;
}

InDegreeStats HnswIndex::in_degree_stats() const {
  InDegreeStats out;
  const std::size_t total = size();
  if (total == 0) return out;
  std::vector<std::uint32_t> indeg(total, 0);
  std::vector<id_t> live_ids;
  live_ids.reserve(live_count());
  for (std::size_t i = 0; i < total; ++i) {
    const auto id = static_cast<id_t>(i);
    if (is_deleted(id)) continue;
    live_ids.push_back(id);
    const id_t* slots = links_of(id, 0);
    const std::size_t cnt = load_link(slots[0]);
    for (std::size_t j = 0; j < cnt; ++j) {
      const id_t dst = load_link(slots[1 + j]);
      if (dst < total && !is_deleted(dst)) ++indeg[dst];
    }
  }
  const std::size_t n = live_ids.size();
  out.live = n;
  if (n == 0) return out;
  std::size_t mn = std::numeric_limits<std::size_t>::max();
  std::size_t mx = 0;
  double sum = 0.0;
  for (const id_t id : live_ids) {
    const std::size_t d = indeg[id];
    sum += static_cast<double>(d);
    if (d < mn) mn = d;
    if (d > mx) mx = d;
    if (d == 0) ++out.zero_count;
    if (d <= 2) ++out.low_count;
  }
  out.mean = sum / static_cast<double>(n);
  out.min = mn;
  out.max = mx;
  out.low_frac = static_cast<double>(out.low_count) / static_cast<double>(n);

  const std::size_t head_end = std::max<std::size_t>(1, n / 2);
  double head_sum = 0.0;
  for (std::size_t i = 0; i < head_end; ++i) head_sum += static_cast<double>(indeg[live_ids[i]]);
  out.head_mean = head_sum / static_cast<double>(head_end);

  const std::size_t tail_len = std::max<std::size_t>(1, n / 5);
  const std::size_t tail_begin = n - tail_len;
  double tail_sum = 0.0;
  for (std::size_t i = tail_begin; i < n; ++i) tail_sum += static_cast<double>(indeg[live_ids[i]]);
  out.tail_mean = tail_sum / static_cast<double>(tail_len);
  out.tail_ratio = out.head_mean > 0.0 ? (out.tail_mean / out.head_mean) : 1.0;
  return out;
}

RepairTailResult HnswIndex::repair_tail(const RepairTailOptions& options) {
  if (!std::isfinite(options.budget_frac) || options.budget_frac < 0.0 || options.budget_frac > 1.0) {
    throw std::invalid_argument("budget_frac must be finite and in [0, 1]");
  }
  if (options.backlinks_per_target == 0) {
    throw std::invalid_argument("backlinks_per_target must be >= 1");
  }
  RepairTailResult res;
  const std::uint64_t entry = entry_.load(std::memory_order_acquire);
  const std::size_t total = size();
  if (entry == kEmpty || total <= 1) return res;

  // 1. Single O(N * M0) scan for exact layer-0 in-degrees and arrival-ordered live node list.
  std::vector<std::uint32_t> indeg(total, 0);
  std::vector<id_t> live_ids;
  live_ids.reserve(live_count());
  for (std::size_t i = 0; i < total; ++i) {
    const auto id = static_cast<id_t>(i);
    if (is_deleted(id)) continue;
    live_ids.push_back(id);
    const id_t* slots = links_of(id, 0);
    const std::size_t cnt = load_link(slots[0]);
    for (std::size_t j = 0; j < cnt; ++j) {
      const id_t dst = load_link(slots[1 + j]);
      if (dst < total && !is_deleted(dst)) ++indeg[dst];
    }
  }
  const std::size_t n = live_ids.size();
  if (n <= 1) return res;

  const auto tail_mean_of = [&]() {
    const std::size_t tail_len = std::max<std::size_t>(1, n / 5);
    double s = 0.0;
    for (std::size_t i = n - tail_len; i < n; ++i) s += static_cast<double>(indeg[live_ids[i]]);
    return s / static_cast<double>(tail_len);
  };
  res.tail_indeg_before = tail_mean_of();

  std::size_t budget = options.budget_nodes > 0
                           ? std::min(options.budget_nodes, n)
                           : static_cast<std::size_t>(std::llround(options.budget_frac * static_cast<double>(n)));
  budget = std::min(budget, n);
  if (budget == 0) {
    res.tail_indeg_after = res.tail_indeg_before;
    return res;
  }

  // 2. Select target nodes according to scope.
  std::vector<id_t> targets;
  if (options.scope == RepairScope::RecentTail) {
    targets.assign(live_ids.end() - static_cast<std::ptrdiff_t>(budget), live_ids.end());
  } else {
    std::vector<id_t> pool;
    if (options.scope == RepairScope::RecentInDeg) {
      const std::size_t pool_len = std::min(n, budget * 2);
      pool.assign(live_ids.end() - static_cast<std::ptrdiff_t>(pool_len), live_ids.end());
    } else {
      pool = live_ids;
    }
    const auto cmp_starved = [&](id_t a, id_t b) {
      if (indeg[a] != indeg[b]) return indeg[a] < indeg[b];
      return a > b;  // break ties toward newer arrivals
    };
    if (budget < pool.size()) {
      std::partial_sort(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(budget), pool.end(), cmp_starved);
      pool.resize(budget);
    } else {
      std::sort(pool.begin(), pool.end(), cmp_starved);
    }
    targets = std::move(pool);
  }

  // 3. Parallel local candidate search on layer 0 (read-only graph access).
  const std::size_t ef = options.ef_repair > 0 ? options.ef_repair : params_.ef_construction;
  const std::size_t k_cand = std::max<std::size_t>(32, options.backlinks_per_target * 4);
  const int top_level = static_cast<int>(entry >> 32) - 1;
  std::vector<std::vector<id_t>> cand_lists(targets.size());
  parallel_for(0, targets.size(), options.threads, [&](std::size_t ti) {
    const id_t u = targets[ti];
    thread_local std::vector<float> vector;
    const float* v = nullptr;
    if (has_full_vectors()) {
      v = full_floats(u, vector);
    } else {
      vector.resize(params_.dim);
      decode(u, vector.data());
      v = vector.data();
    }
    const Scorer scorer(*this, v, /*adc=*/!has_full_vectors() || params_.fast_build);
    SearchStats unused;
    id_t from = u;
    if (load_link(links_of(u, 0)[0]) == 0) {
      from = static_cast<id_t>(entry & 0xffffffffu);
      if (top_level > 0) from = greedy_descend(scorer, from, top_level, 0, unused, nullptr);
    }
    std::vector<Candidate> cands = search_layer(scorer, from, ef, 0, unused, nullptr);
    std::erase_if(cands, [&](const Candidate& c) { return c.id == u || is_deleted(c.id); });
    const std::size_t keep = std::min(cands.size(), k_cand);
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(),
                      [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
    auto& out_ids = cand_lists[ti];
    out_ids.reserve(keep);
    for (std::size_t j = 0; j < keep; ++j) out_ids.push_back(cands[j].id);
  });

  // 4. Deterministic zero-memory-overhead degree-aware rewiring enforcing the in-degree floor guard.
  const std::uint32_t safe_floor = static_cast<std::uint32_t>(
      std::min<std::size_t>(options.min_safe_indeg, std::numeric_limits<std::uint32_t>::max()));
  for (std::size_t ti = 0; ti < targets.size(); ++ti) {
    const id_t u = targets[ti];
    std::size_t added_u = 0;
    for (const id_t v : cand_lists[ti]) {
      if (added_u >= options.backlinks_per_target) break;
      if (v == u || is_deleted(v)) continue;
      id_t* slots = links_of(v, 0);
      const std::size_t cnt = load_link(slots[0]);
      bool exists = false;
      for (std::size_t j = 0; j < cnt; ++j) {
        if (load_link(slots[1 + j]) == u) {
          exists = true;
          break;
        }
      }
      if (exists) continue;
      if (cnt < max_links0_) {
        store_link(slots[1 + cnt], u);
        store_link(slots[0], static_cast<id_t>(cnt + 1));
        ++indeg[u];
        ++added_u;
        ++res.edges_added_free;
      } else {
        // First look for any tombstoned link (always safe to reclaim), else farthest neighbor above tau.
        std::size_t worst_pos = cnt;
        float worst_dist = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < cnt; ++j) {
          const id_t w = load_link(slots[1 + j]);
          if (is_deleted(w)) {
            worst_pos = j;
            break;
          }
          if (indeg[w] <= safe_floor) continue;
          const float dist_vw = pair_distance(v, w);
          if (dist_vw > worst_dist) {
            worst_dist = dist_vw;
            worst_pos = j;
          }
        }
        if (worst_pos == cnt) {
          ++res.edges_skipped_protected;
          continue;
        }
        const id_t old_w = load_link(slots[1 + worst_pos]);
        store_link(slots[1 + worst_pos], u);
        if (!is_deleted(old_w) && indeg[old_w] > 0) --indeg[old_w];
        ++indeg[u];
        ++added_u;
        ++res.edges_replaced;
      }
    }
  }

  res.targets_repaired = targets.size();
  res.tail_indeg_after = tail_mean_of();
  return res;
}

bool HnswIndex::get_vector(std::uint64_t label, float* out) const {
  id_t id;
  {
    std::lock_guard lock(label_lock_);
    const auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) return false;
    id = it->second;
  }
  while (!is_ready(id)) std::this_thread::yield();
  if (has_full_vectors()) {
    std::vector<float> scratch;
    std::memcpy(out, full_floats(id, scratch), params_.dim * sizeof(float));
  } else {
    decode(id, out);  // SQ8 without kept vectors: one code per dimension (nav_dim requires the vectors)
  }
  return true;
}

std::vector<std::uint64_t> HnswIndex::live_labels() const {
  std::lock_guard lock(label_lock_);
  std::vector<std::uint64_t> out;
  out.reserve(label_to_id_.size());
  for (const auto& [label, id] : label_to_id_) out.push_back(label);
  return out;
}

bool HnswIndex::contains(std::uint64_t label) const {
  std::lock_guard lock(label_lock_);
  return label_to_id_.contains(label);
}

int HnswIndex::level_of(std::uint64_t label) const {
  id_t id;
  {
    std::lock_guard lock(label_lock_);
    const auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) throw std::out_of_range("unknown label " + std::to_string(label));
    id = it->second;
  }
  while (!is_ready(id)) std::this_thread::yield();
  return levels_[id];
}

std::vector<std::uint64_t> HnswIndex::neighbors_of(std::uint64_t label, int layer) const {
  id_t id;
  {
    std::lock_guard lock(label_lock_);
    const auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) throw std::out_of_range("unknown label " + std::to_string(label));
    id = it->second;
  }
  while (!is_ready(id)) std::this_thread::yield();
  if (layer < 0 || layer > levels_[id]) return {};
  std::vector<id_t> links;
  copy_links(id, layer, links);
  std::vector<std::uint64_t> result;
  result.reserve(links.size());
  for (id_t n : links) result.push_back(labels_[n]);
  return result;
}

// What an index with these parameters allocates up front, mirroring the constructor's layout:
// the layer-0 block plus, for SQ8 with kept vectors, the full-precision copies.
void HnswIndex::add_int8(std::uint64_t label, const std::int8_t* vector, float scale) {
  if (vector == nullptr) throw std::invalid_argument("int8 vector must be non-null");
  if (!std::isfinite(scale)) throw std::invalid_argument("int8 scale must be finite");
  thread_local std::vector<float> buf;
  buf.resize(params_.dim);
  for (std::size_t i = 0; i < params_.dim; ++i) {
    buf[i] = static_cast<float>(vector[i]) * scale;
  }
  add(label, buf.data());
}

void HnswIndex::clear_payload_links() {
  payload_offsets_.clear();
  payload_edges_.clear();
}

std::size_t HnswIndex::build_payload_links(const std::vector<std::vector<std::uint64_t>>& groups,
                                           std::size_t m_per_node, std::size_t threads) {
  clear_payload_links();
  const std::size_t n = size();
  if (n == 0 || m_per_node == 0 || groups.empty()) return 0;

  std::vector<std::vector<id_t>> adj(n);
  std::vector<std::mutex> adj_locks(kLockStripes);

  // Convert label groups to live internal slot groups.
  std::vector<std::vector<id_t>> slot_groups;
  slot_groups.reserve(groups.size());
  {
    std::lock_guard lock(label_lock_);
    for (const auto& g : groups) {
      std::vector<id_t> sg;
      sg.reserve(g.size());
      for (std::uint64_t lbl : g) {
        const auto it = label_to_id_.find(lbl);
        if (it != label_to_id_.end() && !is_deleted(it->second)) sg.push_back(it->second);
      }
      if (sg.size() >= 2) {
        std::sort(sg.begin(), sg.end());
        sg.erase(std::unique(sg.begin(), sg.end()), sg.end());
        if (sg.size() >= 2) slot_groups.push_back(std::move(sg));
      }
    }
  }
  if (slot_groups.empty()) return 0;

  const std::size_t max_deg = std::min<std::size_t>(m_per_node * 2, 64);
  for (const auto& sg : slot_groups) {
    const std::size_t gs = sg.size();
    const std::size_t cand_cap = std::min<std::size_t>(gs, 256);
    parallel_for(0, gs, threads, [&](std::size_t i) {
      const id_t u = sg[i];
      std::vector<Candidate> cands;
      cands.reserve(cand_cap);
      if (gs <= cand_cap) {
        for (std::size_t j = 0; j < gs; ++j) {
          if (i == j) continue;
          cands.push_back({pair_distance(u, sg[j]), sg[j]});
        }
      } else {
        // Deterministic strided + local window sampling inside large groups.
        const std::size_t stride = std::max<std::size_t>(1, gs / cand_cap);
        const std::size_t start = i % stride;
        for (std::size_t j = start; j < gs && cands.size() < cand_cap; j += stride) {
          if (i == j) continue;
          cands.push_back({pair_distance(u, sg[j]), sg[j]});
        }
      }
      const std::size_t take = std::min(m_per_node, cands.size());
      std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take), cands.end(),
                        [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
      cands.resize(take);

      {
        std::lock_guard lk(adj_locks[u & (kLockStripes - 1)]);
        auto& list = adj[u];
        for (const auto& c : cands) {
          if (list.size() < max_deg && std::find(list.begin(), list.end(), c.id) == list.end()) {
            list.push_back(c.id);
          }
        }
      }
      for (const auto& c : cands) {
        std::lock_guard lk(adj_locks[c.id & (kLockStripes - 1)]);
        auto& rlist = adj[c.id];
        if (rlist.size() < max_deg && std::find(rlist.begin(), rlist.end(), u) == rlist.end()) {
          rlist.push_back(u);
        }
      }
    });
  }

  payload_offsets_.resize(n + 1, 0);
  std::size_t total = 0;
  for (std::size_t i = 0; i < n; ++i) {
    payload_offsets_[i] = static_cast<std::uint32_t>(total);
    total += adj[i].size();
  }
  payload_offsets_[n] = static_cast<std::uint32_t>(total);
  payload_edges_.reserve(total);
  for (std::size_t i = 0; i < n; ++i) {
    payload_edges_.insert(payload_edges_.end(), adj[i].begin(), adj[i].end());
  }
  return total;
}

std::size_t HnswIndex::estimated_bytes(const HnswParams& params) noexcept {
  const bool sq8 = params.quantization == Quantization::SQ8;
  const bool rbq = params.quantization == Quantization::RaBitQ;
  const std::size_t codes = params.nav_dim != 0 ? params.nav_dim : params.dim;
  const std::size_t rbq_padded = rabitq::padded_dim(params.dim);
  const std::size_t rbq_bytes =
      sizeof(rabitq::Factors) + (params.code_bits == 4 ? sq4::bytes(rbq_padded) : rbq_padded / 8);
  const std::size_t links0 = rbq ? rbq_bytes
                             : sq8 ? round_up(sizeof(float) + (params.code_bits == 4 ? sq4::bytes(codes) : codes), sizeof(id_t))
                                   : params.dim * sizeof(float);
  const std::size_t stride = round_up(links0 + (1 + 2 * params.M) * sizeof(id_t), 64);
  std::size_t bytes = stride * params.max_elements;
  if ((sq8 || rbq) && params.keep_vectors) {
    bytes += params.max_elements * params.dim * (params.half_vectors ? sizeof(std::uint16_t) : sizeof(float));
  }
  if (sq8 && params.nav_dim != 0) {
    const std::size_t max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (params.dim > 0 && params.nav_dim > max_floats / params.dim) {
      return std::numeric_limits<std::size_t>::max();
    }
    const std::size_t nav_bytes = params.nav_dim * params.dim * sizeof(float);
    if (nav_bytes > std::numeric_limits<std::size_t>::max() - bytes) {
      return std::numeric_limits<std::size_t>::max();
    }
    bytes += nav_bytes;
  }
  return bytes;
}

std::size_t HnswIndex::memory_bytes() const noexcept {
  std::size_t bytes = node_stride_ * params_.max_elements;
  if (full_) bytes += params_.max_elements * params_.dim * sizeof(float);
  if (half_) bytes += params_.max_elements * params_.dim * sizeof(std::uint16_t);
  bytes += nav_basis_.size() * sizeof(float);
  bytes += params_.max_elements * (sizeof(std::uint64_t) + sizeof(std::int8_t) + 2 * sizeof(std::uint8_t) +
                                   sizeof(std::unique_ptr<id_t[]>));
  bytes += kLockStripes * sizeof(PaddedMutex);
  const std::size_t count = size();
  for (std::size_t i = 0; i < count; ++i) {
    bytes += static_cast<std::size_t>(levels_[i]) * (1 + params_.M) * sizeof(id_t);
  }
  // Rough cost of an unordered_map node plus its bucket pointer.
  bytes += count * (sizeof(std::uint64_t) + sizeof(id_t) + 2 * sizeof(void*)) + params_.max_elements * sizeof(void*);
  return bytes;
}

// ---------------------------------------------------------------------------------------------
// Snapshots
//
// v2 (little-endian): magic, version, dim, metric, max_elements, M, ef_construction, seed,
// quantization, keep_vectors, count, entry, deleted_count, [SQ8: trained, min[], scale[]], then
// per node: vector payload (floats, or SQ8 norm + codes), layer-0 links, label, level, deleted
// flag, upper-layer links, [SQ8 + keep_vectors: full floats]. The format does not depend on
// in-memory padding. v1 (no quantization, no tombstones) is still readable.

void HnswIndex::save(const std::string& path) const {
  ChunkedWriter out(path);
  out.write(kMagic, sizeof(kMagic));
  // A reserved note keeps older snapshot readers compatible. Calibration can
  // move independently of the last completed link pass.
  const auto cursor = std::max<std::uint64_t>(growth_base(), refined_slots_);
  const bool save_cursor = cursor <= size() && (cursor != profile_.calibrated_size || growth_pending_);
  const bool with_profile = save_cursor || !is_default(profile_) || params_.half_vectors || four_bit();
  out.pod(with_profile ? kFormatVersionFlags : params_.nav_dim != 0 ? kFormatVersionNav : kFormatVersion);
  out.pod<std::uint64_t>(params_.dim);
  out.pod<std::uint32_t>(static_cast<std::uint32_t>(params_.metric));
  out.pod<std::uint64_t>(params_.max_elements);
  out.pod<std::uint64_t>(params_.M);
  out.pod<std::uint64_t>(params_.ef_construction);
  out.pod<std::uint64_t>(params_.seed);
  out.pod<std::uint32_t>(static_cast<std::uint32_t>(params_.quantization));
  out.pod<std::uint8_t>(params_.keep_vectors ? 1 : 0);
  if (params_.nav_dim != 0 || with_profile) out.pod<std::uint64_t>(params_.nav_dim);
  if (with_profile) {
    const auto string = [&](const std::string& text) {
      const std::size_t length = std::min(text.size(), kMaxProfileString);
      out.pod<std::uint32_t>(static_cast<std::uint32_t>(length));
      out.write(text.data(), length);
    };
    const IndexProfile& p = profile_;
    // Storage flags: 16-bit full vectors, 4-bit codes. Builds that don't know a flag refuse the file.
    out.pod<std::uint8_t>(static_cast<std::uint8_t>((params_.half_vectors ? 1u : 0u) | (four_bit() ? 2u : 0u)));
    out.pod<std::uint64_t>(p.k);
    out.pod<std::uint64_t>(p.ef);
    out.pod<std::uint64_t>(p.rerank);
    out.pod<float>(p.rerank_z);
    out.pod<float>(p.recall_target);
    out.pod<float>(p.recall_measured);
    out.pod<std::uint64_t>(p.calibrated_size);
    out.pod<float>(p.nav_variance);
    out.pod<std::uint8_t>(static_cast<std::uint8_t>((p.refined ? 1 : 0) | (p.built_on_codes ? 2 : 0)));
    out.pod<std::uint8_t>(p.filled ? 1 : 0);
    out.pod<std::uint64_t>(p.prefetch_depth);
    out.pod<std::uint64_t>(p.prefetch_lines);
    string(p.machine);
    const std::size_t notes = std::min<std::size_t>(p.notes.size(), save_cursor ? 255 : 256);
    out.pod<std::uint32_t>(static_cast<std::uint32_t>(notes + save_cursor));
    if (save_cursor) {
      string("__epzero_growth_v1");
      string((growth_pending_ ? "p" : "c") + std::to_string(cursor));
    }
    for (std::size_t i = 0; i < notes; ++i) {
      string(p.notes[i].first);
      string(p.notes[i].second);
    }
  }
  const std::size_t count = size();
  out.pod<std::uint64_t>(count);
  out.pod<std::uint64_t>(entry_.load(std::memory_order_acquire));
  out.pod<std::uint64_t>(deleted_count());
  if (sq8()) {
    out.pod<std::uint8_t>(sq8_scale_.empty() ? 0 : 1);
    if (!sq8_scale_.empty()) {
      out.array(sq8_min_.data(), code_dim());
      out.array(sq8_scale_.data(), code_dim());
      if (params_.nav_dim != 0) out.array(nav_basis_.data(), nav_basis_.size());
    }
  }
  if (rabitq()) {
    out.pod<std::uint8_t>(rbq_center_.empty() ? 0 : 1);
    if (!rbq_center_.empty()) {
      out.array(rbq_center_.data(), params_.dim);
      out.array(rbq_signs_.data(), rbq_signs_.size());
    }
  }

  for (id_t id = 0; id < count; ++id) {
    std::lock_guard lock(node_lock(id));
    if (rabitq()) {
      out.array(reinterpret_cast<const std::uint8_t*>(record(id)), rabitq_record_bytes());
    } else if (sq8()) {
      out.pod(code_norm(id));
      out.array(codes_of(id), code_bytes());
    } else {
      out.array(full_vector(id), params_.dim);
    }
    out.array(links_of(id, 0), 1 + max_links0_);
    out.pod(labels_[id]);
    out.pod(levels_[id]);
    out.pod<std::uint8_t>(is_deleted(id) ? 1 : 0);
    if (levels_[id] > 0) out.array(upper_links_[id].get(), static_cast<std::size_t>(levels_[id]) * (1 + params_.M));
    if (full_) out.array(full_vector(id), params_.dim);
    if (half_) out.array(half_vector(id), params_.dim);
  }
  out.finish();
}

// Every link must name a loaded node that exists on the link's layer: a search follows links
// blindly, and an upper-layer list of a node that doesn't reach that layer doesn't exist (a corrupt
// file could otherwise make it read out of bounds or through a null list).
bool HnswIndex::links_are_valid(std::size_t count) const noexcept {
  for (id_t id = 0; id < count; ++id) {
    for (int layer = 0; layer <= levels_[id]; ++layer) {
      const id_t* links = links_of(id, layer);
      if (links[0] > max_links(layer)) return false;
      for (id_t i = 1; i <= links[0]; ++i) {
        if (links[i] >= count || levels_[links[i]] < layer) return false;
      }
    }
  }
  return true;
}

std::unique_ptr<HnswIndex> HnswIndex::load(const std::string& path, std::size_t max_bytes) {
  ChunkedReader in(path);
  char magic[sizeof(kMagic)];
  in.read(magic, sizeof(magic));
  if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 && std::memcmp(magic, kLegacyMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error(path + " is not an Epzero index");
  }
  const auto version = in.pod<std::uint32_t>();
  if (version < 1 || version > kFormatVersionFlags) throw std::runtime_error(path + ": unsupported format version");

  HnswParams params;
  params.dim = in.pod<std::uint64_t>();
  const auto metric_raw = in.pod<std::uint32_t>();
  if (metric_raw > static_cast<std::uint32_t>(Metric::Cosine)) {
    throw std::runtime_error(path + ": bad metric");
  }
  params.metric = static_cast<Metric>(metric_raw);
  params.max_elements = in.pod<std::uint64_t>();
  params.M = in.pod<std::uint64_t>();
  params.ef_construction = in.pod<std::uint64_t>();
  params.seed = in.pod<std::uint64_t>();
  if (version >= 2) {
    const auto quantization = in.pod<std::uint32_t>();
    if (quantization > static_cast<std::uint32_t>(Quantization::RaBitQ)) throw std::runtime_error(path + ": bad quantization");
    params.quantization = static_cast<Quantization>(quantization);
    params.keep_vectors = in.pod<std::uint8_t>() != 0;
  }
  if (version >= kFormatVersionNav) params.nav_dim = in.pod<std::uint64_t>();
  IndexProfile profile;
  if (version >= kFormatVersionProfile) {
    const auto string = [&] {
      const auto length = in.pod<std::uint32_t>();
      if (length > kMaxProfileString) throw std::runtime_error(path + ": corrupt profile");
      std::string text(length, '\0');
      in.read(text.data(), length);
      return text;
    };
    if (version >= kFormatVersionFlags) {
      const auto flags = in.pod<std::uint8_t>();
      if ((flags & ~3u) != 0) throw std::runtime_error(path + ": unsupported storage flags");
      params.half_vectors = (flags & 1u) != 0;
      params.code_bits = (flags & 2u) != 0 ? 4 : 8;
    }
    profile.k = in.pod<std::uint64_t>();
    profile.ef = in.pod<std::uint64_t>();
    profile.rerank = in.pod<std::uint64_t>();
    profile.rerank_z = in.pod<float>();
    profile.recall_target = in.pod<float>();
    profile.recall_measured = in.pod<float>();
    if (version >= kFormatVersionFlags) {
      profile.calibrated_size = in.pod<std::uint64_t>();
      profile.nav_variance = in.pod<float>();
    }
    const auto passes = in.pod<std::uint8_t>();
    profile.refined = (passes & 1) != 0;
    profile.built_on_codes = (passes & 2) != 0;
    profile.filled = in.pod<std::uint8_t>() != 0;
    profile.prefetch_depth = in.pod<std::uint64_t>();
    profile.prefetch_lines = in.pod<std::uint64_t>();
    profile.machine = string();
    const auto notes = in.pod<std::uint32_t>();
    if (notes > 256) throw std::runtime_error(path + ": corrupt profile");
    for (std::uint32_t i = 0; i < notes; ++i) {
      auto setting = string();
      profile.notes.emplace_back(std::move(setting), string());
    }
    if (profile.k == 0 || profile.k > (1u << 20) || profile.ef == 0 || profile.ef > (1u << 24) ||
        profile.rerank > (1u << 24) || !(profile.rerank_z >= 0.0f && profile.rerank_z < 1e6f) ||
        profile.prefetch_lines == 0 || profile.prefetch_lines > 64) {
      throw std::runtime_error(path + ": corrupt profile");
    }
  }
  const std::size_t count = in.pod<std::uint64_t>();
  const std::uint64_t entry = in.pod<std::uint64_t>();
  if (version >= 2) (void)in.pod<std::uint64_t>();  // deleted count, recomputed from the flags
  if (params.dim == 0 || params.dim > (1u << 20) || params.M < 2 || params.M > kMaxM || count > params.max_elements ||
      params.max_elements >= std::numeric_limits<id_t>::max()) {
    throw std::runtime_error(path + ": corrupt header");
  }
  // Every node stores at least its vector (or codes), its layer-0 list, label and level: a header
  // claiming more nodes than the file can hold is corrupt, and is caught before allocating.
  const bool sq8_file = params.quantization == Quantization::SQ8;
  const bool rbq_file = params.quantization == Quantization::RaBitQ;
  if (params.nav_dim != 0 && (!sq8_file || params.nav_dim >= params.dim)) {
    throw std::runtime_error(path + ": corrupt nav_dim");
  }
  if (rbq_file && params.code_bits != 4 && !params.keep_vectors) throw std::runtime_error(path + ": corrupt header");
  const std::size_t sq8_code_bytes =
      params.code_bits == 4 ? sq4::bytes(params.nav_dim != 0 ? params.nav_dim : params.dim)
                            : (params.nav_dim != 0 ? params.nav_dim : params.dim);
  const std::size_t rbq_padded_file = rabitq::padded_dim(params.dim);
  const std::size_t rbq_rec_bytes =
      sizeof(rabitq::Factors) + (params.code_bits == 4 ? sq4::bytes(rbq_padded_file) : rbq_padded_file / 8);
  const std::size_t per_node = (rbq_file  ? rbq_rec_bytes
                                : sq8_file ? sizeof(float) + sq8_code_bytes
                                           : params.dim * sizeof(float)) +
                               (1 + 2 * params.M) * sizeof(id_t) + sizeof(std::uint64_t) + 1;
  const std::uint64_t file_size = std::filesystem::file_size(path);
  if (count > file_size / per_node) throw std::runtime_error(path + ": truncated");
  if (max_bytes != 0 && estimated_bytes(params) > max_bytes) {
    throw std::runtime_error(path + ": the index would need " + std::to_string(estimated_bytes(params) >> 20) +
                             " MiB, over the " + std::to_string(max_bytes >> 20) + " MiB limit");
  }

  auto index = std::make_unique<HnswIndex>(params);
  // A prefetch setting is a measurement of one kind of machine: keep it only on the same kind.
  if (!profile.machine.empty() && profile.machine.front() != '/' && profile.machine == machine_name()) {
    index->set_prefetch(profile.prefetch_depth, profile.prefetch_lines);
  }
  for (auto it = profile.notes.begin(); it != profile.notes.end();) {
    if (it->first != "__epzero_growth_v1") {
      ++it;
      continue;
    }
    const auto& value = it->second;
    if (index->growth_base_ != kNoGrowthBase || value.size() < 2 || (value[0] != 'p' && value[0] != 'c'))
      throw std::runtime_error(path + ": corrupt growth cursor");
    const auto* end = value.data() + value.size();
    const auto result = std::from_chars(value.data() + 1, end, index->growth_base_);
    index->growth_pending_ = value[0] == 'p';
    if (result.ec != std::errc{} || result.ptr != end || index->growth_base_ > count ||
        (index->growth_pending_ && index->growth_base_ == count))
      throw std::runtime_error(path + ": corrupt growth cursor");
    it = profile.notes.erase(it);
  }
  index->profile_ = std::move(profile);
  if (index->sq8() && in.pod<std::uint8_t>() != 0) {
    index->sq8_min_.resize(index->code_dim());
    index->sq8_scale_.resize(index->code_dim());
    in.array(index->sq8_min_.data(), index->code_dim());
    in.array(index->sq8_scale_.data(), index->code_dim());
    if (params.nav_dim != 0) {
      const std::uint64_t nav_floats =
          static_cast<std::uint64_t>(params.nav_dim) * static_cast<std::uint64_t>(params.dim);
      if (nav_floats > file_size / sizeof(float)) {
        throw std::runtime_error(path + ": truncated nav_basis");
      }
      index->nav_basis_.resize(static_cast<std::size_t>(nav_floats));
      in.array(index->nav_basis_.data(), index->nav_basis_.size());
      index->prepare_query_projection();
    }
  }
  if (index->rabitq() && in.pod<std::uint8_t>() != 0) {
    index->rbq_center_.resize(params.dim);
    index->rbq_signs_.resize(3 * index->rbq_padded_);
    in.array(index->rbq_center_.data(), params.dim);
    in.array(index->rbq_signs_.data(), index->rbq_signs_.size());
    for (const std::int8_t s : index->rbq_signs_) {
      if (s != 1 && s != -1) throw std::runtime_error(path + ": corrupt RaBitQ rotation");
    }
  }
  std::size_t deleted = 0;
  for (id_t id = 0; id < count; ++id) {
    if (index->rabitq()) {
      in.read(index->record(id), index->rabitq_record_bytes());
    } else if (index->sq8()) {
      in.read(index->record(id), sizeof(float) + index->code_bytes());
    } else {
      in.array(reinterpret_cast<float*>(index->record(id)), params.dim);
    }
    id_t* links0 = index->links_of(id, 0);
    in.array(links0, 1 + index->max_links0_);
    index->labels_[id] = in.pod<std::uint64_t>();
    const auto level = in.pod<std::int8_t>();
    const bool is_deleted = version >= 2 && in.pod<std::uint8_t>() != 0;
    if (level < 0 || level > kMaxLevel || links0[0] > index->max_links0_) {
      throw std::runtime_error(path + ": corrupt node record");
    }
    index->levels_[id] = level;
    if (level > 0) {
      const std::size_t n = static_cast<std::size_t>(level) * (1 + params.M);
      index->upper_links_[id] = std::make_unique<id_t[]>(n);
      in.array(index->upper_links_[id].get(), n);
    }
    if (index->full_) in.array(index->full_.get() + static_cast<std::size_t>(id) * params.dim, params.dim);
    if (index->half_) in.array(index->half_.get() + static_cast<std::size_t>(id) * params.dim, params.dim);
    if (is_deleted) {
      index->deleted_[id] = 1;
      ++deleted;
    } else if (!index->label_to_id_.emplace(index->labels_[id], id).second) {
      throw std::runtime_error(path + ": duplicate live label");
    }
    index->ready_[id] = 1;
  }

  if (!index->links_are_valid(count)) throw std::runtime_error(path + ": corrupt neighbor list");
  const id_t entry_id = static_cast<id_t>(entry & 0xffffffffu);
  const std::uint64_t entry_level_plus_one = entry >> 32;  // unsigned: a crafted value can't overflow
  // An empty index has no entry point; otherwise it must be a node on its own top layer.
  if (count == 0 ? entry != kEmpty : (entry_id >= count || entry_level_plus_one != static_cast<std::uint64_t>(index->levels_[entry_id]) + 1)) {
    throw std::runtime_error(path + ": corrupt entry point");
  }

  index->deleted_count_.store(deleted, std::memory_order_release);
  index->count_.store(count, std::memory_order_release);
  index->entry_.store(entry, std::memory_order_release);
  return index;
}


namespace {

constexpr char kGraphMagic[8] = {'E', 'P', 'Z', 'R', 'G', 'R', 'P', 'H'};
constexpr char kLegacyGraphMagic[8] = {'O', 'R', 'Y', 'X', 'G', 'R', 'P', 'H'};  // from before the rename
constexpr std::uint32_t kGraphVersion = 1;

class ByteWriter {
 public:
  template <typename T>
  void pod(T value) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(T));
  }
  std::vector<std::uint8_t> bytes;
};

class ByteReader {
 public:
  ByteReader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}
  template <typename T>
  T pod() {
    if (size_ - pos_ < sizeof(T)) throw std::runtime_error("graph: truncated");
    T value;
    std::memcpy(&value, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return value;
  }
  bool done() const noexcept { return pos_ == size_; }

 private:
  const std::uint8_t* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

}  // namespace

std::vector<std::uint8_t> HnswIndex::export_graph() const {
  if (quantized()) throw std::logic_error("export_graph: only full-precision indexes");
  if (deleted_count() != 0) throw std::logic_error("export_graph: compact the index first");
  if (max_links0_ > 0xff) throw std::logic_error("export_graph: M too large for the format");
  const std::size_t count = size();
  const bool narrow = count <= 0xffff;
  ByteWriter out;
  for (char c : kGraphMagic) out.pod(c);
  out.pod(kGraphVersion);
  out.pod<std::uint64_t>(params_.dim);
  out.pod<std::uint32_t>(static_cast<std::uint32_t>(params_.metric));
  out.pod<std::uint64_t>(params_.M);
  out.pod<std::uint64_t>(params_.ef_construction);
  out.pod<std::uint64_t>(count);
  out.pod<std::uint64_t>(entry_.load(std::memory_order_acquire));
  out.pod<std::uint8_t>(narrow ? 2 : 4);
  auto links = [&](const id_t* list) {
    out.pod(static_cast<std::uint8_t>(list[0]));
    for (id_t i = 1; i <= list[0]; ++i) {
      if (narrow) out.pod(static_cast<std::uint16_t>(list[i]));
      else out.pod(list[i]);
    }
  };
  for (id_t id = 0; id < count; ++id) {
    std::lock_guard lock(node_lock(id));
    out.pod(labels_[id]);
    out.pod(levels_[id]);
    for (int layer = 0; layer <= levels_[id]; ++layer) links(links_of(id, layer));
  }
  return std::move(out.bytes);
}

std::unique_ptr<HnswIndex> HnswIndex::import_graph(const HnswParams& params, const float* vectors, std::size_t n,
                                                   const std::uint8_t* bytes, std::size_t size) {
  ByteReader in(bytes, size);
  char magic[sizeof(kGraphMagic)];
  for (char& c : magic) c = in.pod<char>();
  if (std::memcmp(magic, kGraphMagic, sizeof(magic)) != 0 && std::memcmp(magic, kLegacyGraphMagic, sizeof(magic)) != 0) {
    throw std::runtime_error("graph: not an Epzero graph");
  }
  if (in.pod<std::uint32_t>() != kGraphVersion) throw std::runtime_error("graph: unsupported version");
  const auto dim = in.pod<std::uint64_t>();
  const auto metric = static_cast<Metric>(in.pod<std::uint32_t>());
  const auto M = in.pod<std::uint64_t>();
  const auto ef_construction = in.pod<std::uint64_t>();
  const auto count = in.pod<std::uint64_t>();
  const auto entry = in.pod<std::uint64_t>();
  const auto width = in.pod<std::uint8_t>();
  if (dim != params.dim || metric != params.metric || M != params.M || params.quantization != Quantization::None) {
    throw std::runtime_error("graph: built with different parameters");
  }
  if (count > n || count > params.max_elements || (width != 2 && width != 4)) throw std::runtime_error("graph: corrupt header");

  HnswParams actual = params;
  actual.ef_construction = ef_construction;
  auto index = std::make_unique<HnswIndex>(actual);
  std::vector<float> normalized(dim);
  for (id_t id = 0; id < count; ++id) {
    const auto label = in.pod<std::uint64_t>();
    const auto level = in.pod<std::int8_t>();
    if (label >= n || level < 0 || level > kMaxLevel) throw std::runtime_error("graph: corrupt node");
    if (!index->label_to_id_.emplace(label, id).second) throw std::runtime_error("graph: duplicate label");
    index->labels_[id] = label;
    index->levels_[id] = level;
    const float* vector = vectors + label * dim;
    if (metric == Metric::Cosine) {
      std::copy(vector, vector + dim, normalized.begin());
      normalize(normalized.data(), dim);
      vector = normalized.data();
    }
    std::memcpy(index->record(id), vector, dim * sizeof(float));
    if (level > 0) index->upper_links_[id] = std::make_unique<id_t[]>(static_cast<std::size_t>(level) * (1 + M));
    for (int layer = 0; layer <= level; ++layer) {
      id_t* list = index->links_of(id, layer);
      const std::size_t links = in.pod<std::uint8_t>();
      if (links > index->max_links(layer)) throw std::runtime_error("graph: corrupt neighbor list");
      list[0] = static_cast<id_t>(links);
      for (std::size_t i = 1; i <= links; ++i) {
        const id_t neighbor = width == 2 ? in.pod<std::uint16_t>() : in.pod<std::uint32_t>();
        if (neighbor >= count) throw std::runtime_error("graph: link out of range");
        list[i] = neighbor;
      }
    }
    index->ready_[id] = 1;
  }
  if (!in.done()) throw std::runtime_error("graph: trailing bytes");
  if (!index->links_are_valid(count)) throw std::runtime_error("graph: link to a node not on that layer");
  const id_t entry_id = static_cast<id_t>(entry & 0xffffffffu);
  const std::uint64_t entry_level_plus_one = entry >> 32;  // unsigned: a crafted value can't overflow
  if (count == 0 ? entry != kEmpty : (entry_id >= count || entry_level_plus_one != static_cast<std::uint64_t>(index->levels_[entry_id]) + 1)) {
    throw std::runtime_error("graph: corrupt entry point");
  }
  index->count_.store(count, std::memory_order_release);
  index->entry_.store(entry, std::memory_order_release);
  return index;
}

}  // namespace epzero
