#include "epzero/sparse.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>

namespace epzero {
namespace {

constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'S', 'P', 'R', 'S'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kMaxDocs = 100'000'000ull;
constexpr std::uint64_t kMaxPostings = 1'000'000'000ull;

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream& in) {
  T value{};
  if (!in.read(reinterpret_cast<char*>(&value), sizeof(T))) {
    throw std::runtime_error("sparse index file is truncated");
  }
  return value;
}

struct TopKEntry {
  float score;
  std::uint64_t label;
  // Min-heap order: lowest score (and largest label on ties) at top so it gets evicted first.
  bool operator>(const TopKEntry& o) const noexcept {
    if (score != o.score) return score > o.score;
    return label < o.label;
  }
};

std::vector<std::pair<std::uint32_t, float>> canonicalize(const std::uint32_t* indices, const float* values,
                                                          std::size_t count) {
  std::vector<std::pair<std::uint32_t, float>> pairs;
  pairs.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float w = values[i];
    if (!std::isfinite(w)) throw std::invalid_argument("sparse vector weights must be finite");
    if (w != 0.0f) pairs.emplace_back(indices[i], w);
  }
  if (pairs.size() <= 1) return pairs;
  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::size_t write = 0;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (write > 0 && pairs[write - 1].first == pairs[i].first) {
      pairs[write - 1].second += pairs[i].second;
      if (!std::isfinite(pairs[write - 1].second)) {
        throw std::invalid_argument("sum of weights for a sparse dimension exceeds float32 range");
      }
    } else {
      pairs[write++] = pairs[i];
    }
  }
  pairs.resize(write);
  std::erase_if(pairs, [](const auto& kv) { return kv.second == 0.0f; });
  return pairs;
}

}  // namespace

SparseIndex::SparseIndex(SparseIndex&& other) noexcept {
  std::unique_lock lock(other.lock_);
  lists_ = std::move(other.lists_);
  docs_ = std::move(other.docs_);
  slot_of_ = std::move(other.slot_of_);
  live_ = other.live_;
  negative_docs_ = other.negative_docs_;
  other.live_ = 0;
  other.negative_docs_ = 0;
}

SparseIndex& SparseIndex::operator=(SparseIndex&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(lock_, other.lock_);
    lists_ = std::move(other.lists_);
    docs_ = std::move(other.docs_);
    slot_of_ = std::move(other.slot_of_);
    live_ = other.live_;
    negative_docs_ = other.negative_docs_;
    other.live_ = 0;
    other.negative_docs_ = 0;
  }
  return *this;
}

void SparseIndex::remove_locked(std::uint64_t label) {
  const auto it = slot_of_.find(label);
  if (it == slot_of_.end()) return;
  Doc& doc = docs_[it->second];
  if (doc.live) {
    doc.live = false;
    --live_;
    doc.dims.clear();
  }
  slot_of_.erase(it);
}

void SparseIndex::maybe_auto_compact_locked() {
  // Match TextIndex's automatic cleanup trigger: compact once >= 1,024 slots exist and dead docs are the majority.
  if (docs_.size() >= 1024 && live_ * 2 <= docs_.size()) {
    SparseIndex fresh = compacted_locked();
    lists_ = std::move(fresh.lists_);
    docs_ = std::move(fresh.docs_);
    slot_of_ = std::move(fresh.slot_of_);
    live_ = fresh.live_;
    negative_docs_ = fresh.negative_docs_;
  }
}

void SparseIndex::add(std::uint64_t label, const std::uint32_t* indices, const float* values, std::size_t count) {
  if (count > 0 && (indices == nullptr || values == nullptr)) {
    throw std::invalid_argument("sparse indices and values must be non-null when count > 0");
  }
  auto entries = canonicalize(indices, values, count);

  std::unique_lock lock(lock_);
  remove_locked(label);
  if (docs_.size() >= std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("sparse index reached maximum document slots; call compacted()");
  }
  const auto slot = static_cast<std::uint32_t>(docs_.size());
  Doc doc;
  doc.label = label;
  doc.live = true;
  doc.dims.reserve(entries.size());

  bool doc_has_neg = false;
  for (const auto& [dim, w] : entries) {
    doc.dims.push_back(dim);
    PostingList& list = lists_[dim];
    const std::size_t idx = list.postings.size();
    list.postings.push_back(Posting{slot, w});
    const std::size_t block = idx / kBlockSize;
    if (block == list.block_max.size()) {
      list.block_max.push_back(w > 0.0f ? w : 0.0f);
      list.block_last_doc.push_back(slot);
    } else {
      if (w > list.block_max[block]) list.block_max[block] = w;
      list.block_last_doc[block] = slot;
    }
    if (w > list.max_weight) list.max_weight = w;
    if (w < 0.0f) {
      list.has_negative = true;
      doc_has_neg = true;
    }
  }
  if (doc_has_neg) ++negative_docs_;
  docs_.push_back(std::move(doc));
  slot_of_.emplace(label, slot);
  ++live_;
  maybe_auto_compact_locked();
}

bool SparseIndex::remove(std::uint64_t label) {
  std::unique_lock lock(lock_);
  const auto it = slot_of_.find(label);
  if (it == slot_of_.end()) return false;
  remove_locked(label);
  maybe_auto_compact_locked();
  return true;
}

std::vector<SearchResult> SparseIndex::search_locked(const std::uint32_t* indices, const float* values,
                                                     std::size_t count, std::size_t k,
                                                     const std::vector<std::uint8_t>* allowed_slots) const {
  if (k == 0 || count == 0 || live_ == 0) return {};
  auto q = canonicalize(indices, values, count);
  if (q.empty()) return {};

  struct Cursor {
    const PostingList* list = nullptr;
    float q_weight = 0.0f;
    float max_contrib = 0.0f;
    std::size_t pos = 0;
    std::size_t block = 0;

    std::uint32_t doc() const noexcept { return list->postings[pos].doc; }
    bool exhausted() const noexcept { return pos >= list->postings.size(); }

    void advance_to(std::uint32_t target) noexcept {
      const auto& p = list->postings;
      const std::size_t n = p.size();
      if (pos >= n || p[pos].doc >= target) return;
      // Jump across blocks using block_last_doc.
      const std::size_t num_blocks = list->block_last_doc.size();
      while (block < num_blocks && list->block_last_doc[block] < target) {
        ++block;
      }
      if (block >= num_blocks) {
        pos = n;
        return;
      }
      std::size_t lo = std::max(pos, block * kBlockSize);
      std::size_t hi = std::min(n, (block + 1) * kBlockSize);
      // Binary search within the target block.
      while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        if (p[mid].doc < target) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      pos = lo;
      if (pos < n) block = pos / kBlockSize;
    }

    float block_upper_for(std::uint32_t target_doc) noexcept {
      const std::size_t num_blocks = list->block_last_doc.size();
      std::size_t b = block;
      while (b < num_blocks && list->block_last_doc[b] < target_doc) ++b;
      if (b >= num_blocks) return 0.0f;
      return q_weight * list->block_max[b];
    }

    std::uint32_t block_end_for(std::uint32_t target_doc) const noexcept {
      const std::size_t num_blocks = list->block_last_doc.size();
      std::size_t b = block;
      while (b < num_blocks && list->block_last_doc[b] < target_doc) ++b;
      if (b >= num_blocks) return std::numeric_limits<std::uint32_t>::max();
      return list->block_last_doc[b];
    }
  };

  bool all_non_negative = (negative_docs_ == 0);
  std::vector<Cursor> cursors;
  cursors.reserve(q.size());
  for (const auto& [dim, qw] : q) {
    if (qw < 0.0f) all_non_negative = false;
    const auto it = lists_.find(dim);
    if (it == lists_.end() || it->second.postings.empty()) continue;
    if (it->second.has_negative) all_non_negative = false;
    cursors.push_back(Cursor{&it->second, qw, qw * it->second.max_weight, 0, 0});
  }
  if (cursors.empty()) return {};

  std::priority_queue<TopKEntry, std::vector<TopKEntry>, std::greater<TopKEntry>> heap;

  if (!all_non_negative) {
    // Exact accumulator path for signed sparse vectors.
    std::unordered_map<std::uint32_t, float> acc;
    for (const auto& c : cursors) {
      for (const Posting& p : c.list->postings) {
        if (!docs_[p.doc].live) continue;
        if (allowed_slots && !(*allowed_slots)[p.doc]) continue;
        acc[p.doc] += c.q_weight * p.weight;
      }
    }
    for (const auto& [slot, score] : acc) {
      const std::uint64_t label = docs_[slot].label;
      if (heap.size() < k) {
        heap.push(TopKEntry{score, label});
      } else if (score > heap.top().score || (score == heap.top().score && label < heap.top().label)) {
        heap.pop();
        heap.push(TopKEntry{score, label});
      }
    }
  } else {
    // Block-Max WAND over non-negative posting lists.
    auto sort_cursors = [&]() {
      std::erase_if(cursors, [](const Cursor& c) { return c.exhausted(); });
      std::sort(cursors.begin(), cursors.end(), [](const Cursor& a, const Cursor& b) { return a.doc() < b.doc(); });
    };

    float threshold = 0.0f;
    sort_cursors();

    while (!cursors.empty()) {
      // Find pivot cursor where cumulative list upper bound exceeds threshold.
      float upper = 0.0f;
      std::size_t pivot = cursors.size();
      for (std::size_t i = 0; i < cursors.size(); ++i) {
        upper += cursors[i].max_contrib;
        if (upper > threshold || heap.size() < k) {
          pivot = i;
          break;
        }
      }
      if (pivot == cursors.size()) break;

      const std::uint32_t pivot_doc = cursors[pivot].doc();
      // Include all cursors also positioned at pivot_doc.
      while (pivot + 1 < cursors.size() && cursors[pivot + 1].doc() == pivot_doc) {
        ++pivot;
      }

      // Compute tighter Block-Max upper bound at pivot_doc.
      float block_upper = 0.0f;
      for (std::size_t i = 0; i <= pivot; ++i) {
        block_upper += cursors[i].block_upper_for(pivot_doc);
      }
      if (heap.size() >= k && block_upper * (1.0f + 1e-5f) + 1e-5f < threshold) {
        // Safe skip target (Ding & Suel BMW): cannot skip past the shallowest block boundary
        // among cursors 0..pivot, NOR past cursors[pivot + 1].doc() where another term becomes active.
        std::uint32_t next_doc = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t i = 0; i <= pivot; ++i) {
          next_doc = std::min(next_doc, cursors[i].block_end_for(pivot_doc));
        }
        std::uint32_t target = (next_doc < std::numeric_limits<std::uint32_t>::max()) ? next_doc + 1 : next_doc;
        if (pivot + 1 < cursors.size()) {
          target = std::min(target, cursors[pivot + 1].doc());
        }
        if (pivot_doc < std::numeric_limits<std::uint32_t>::max() && target <= pivot_doc) {
          target = pivot_doc + 1;
        }
        // Advance the list among 0..pivot with the most remaining postings to target.
        std::size_t pick = 0;
        for (std::size_t i = 1; i <= pivot; ++i) {
          if (cursors[i].list->postings.size() - cursors[i].pos >
              cursors[pick].list->postings.size() - cursors[pick].pos) {
            pick = i;
          }
        }
        if (target <= cursors[pick].doc()) {
          ++cursors[pick].pos;
          if (!cursors[pick].exhausted()) cursors[pick].block = cursors[pick].pos / kBlockSize;
        } else {
          cursors[pick].advance_to(target);
        }
        sort_cursors();
        continue;
      }

      if (cursors[0].doc() == pivot_doc) {
        // Evaluate pivot_doc across all cursors aligned at pivot_doc.
        const bool eval = docs_[pivot_doc].live && (!allowed_slots || (*allowed_slots)[pivot_doc]);
        float score = 0.0f;
        for (std::size_t i = 0; i <= pivot; ++i) {
          if (eval) score += cursors[i].q_weight * cursors[i].list->postings[cursors[i].pos].weight;
          ++cursors[i].pos;
          if (!cursors[i].exhausted()) cursors[i].block = cursors[i].pos / kBlockSize;
        }
        if (eval) {
          const std::uint64_t label = docs_[pivot_doc].label;
          if (heap.size() < k) {
            heap.push(TopKEntry{score, label});
            if (heap.size() == k) threshold = heap.top().score;
          } else if (score > threshold || (score == threshold && label < heap.top().label)) {
            heap.pop();
            heap.push(TopKEntry{score, label});
            threshold = heap.top().score;
          }
        }
        sort_cursors();
      } else {
        // Align a preceding cursor to pivot_doc.
        cursors[0].advance_to(pivot_doc);
        sort_cursors();
      }
    }
  }

  std::vector<SearchResult> results;
  results.reserve(heap.size());
  while (!heap.empty()) {
    results.push_back(SearchResult{heap.top().label, -heap.top().score});
    heap.pop();
  }
  std::reverse(results.begin(), results.end());
  return results;
}

std::vector<SearchResult> SparseIndex::search(const std::uint32_t* indices, const float* values, std::size_t count,
                                              std::size_t k) const {
  if (count > 0 && (indices == nullptr || values == nullptr)) {
    throw std::invalid_argument("sparse query indices and values must be non-null when count > 0");
  }
  std::shared_lock lock(lock_);
  return search_locked(indices, values, count, k, nullptr);
}

std::vector<SearchResult> SparseIndex::search_filtered(const std::uint32_t* indices, const float* values,
                                                       std::size_t count, std::size_t k,
                                                       const std::uint64_t* allowed_labels,
                                                       std::size_t allowed_count) const {
  if (count > 0 && (indices == nullptr || values == nullptr)) {
    throw std::invalid_argument("sparse query indices and values must be non-null when count > 0");
  }
  if (allowed_count == 0) return {};
  if (allowed_labels == nullptr) throw std::invalid_argument("allowed_labels must be non-null");

  std::shared_lock lock(lock_);
  std::vector<std::uint8_t> allowed_slots(docs_.size(), 0);
  std::size_t matched = 0;
  for (std::size_t i = 0; i < allowed_count; ++i) {
    if (const auto it = slot_of_.find(allowed_labels[i]); it != slot_of_.end()) {
      if (!allowed_slots[it->second]) {
        allowed_slots[it->second] = 1;
        ++matched;
      }
    }
  }
  if (matched == 0) return {};
  return search_locked(indices, values, count, k, &allowed_slots);
}

std::size_t SparseIndex::size() const {
  std::shared_lock lock(lock_);
  return live_;
}

std::vector<std::uint64_t> SparseIndex::live_labels() const {
  std::shared_lock lock(lock_);
  std::vector<std::uint64_t> labels;
  labels.reserve(slot_of_.size());
  for (const auto& [label, slot] : slot_of_) labels.push_back(label);
  return labels;
}

bool SparseIndex::contains(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  return slot_of_.contains(label);
}

SparseIndex::StorageStats SparseIndex::storage_stats() const {
  std::shared_lock lock(lock_);
  StorageStats s;
  s.documents = live_;
  s.document_slots = docs_.size();
  s.dimensions = lists_.size();
  for (const auto& [dim, list] : lists_) {
    s.postings += list.postings.size();
    s.blocks += list.block_max.size();
  }
  return s;
}

SparseIndex SparseIndex::compacted_locked() const {
  SparseIndex out;
  // Reconstruct per-document sparse vectors from live postings.
  std::unordered_map<std::uint32_t, std::vector<std::pair<std::uint32_t, float>>> per_doc;
  per_doc.reserve(live_);
  for (const auto& [dim, list] : lists_) {
    for (const Posting& p : list.postings) {
      if (docs_[p.doc].live) {
        per_doc[p.doc].emplace_back(dim, p.weight);
      }
    }
  }
  std::vector<std::uint32_t> idx;
  std::vector<float> vals;
  for (std::uint32_t slot = 0; slot < docs_.size(); ++slot) {
    if (!docs_[slot].live) continue;
    idx.clear();
    vals.clear();
    if (const auto it = per_doc.find(slot); it != per_doc.end()) {
      for (const auto& [d, w] : it->second) {
        idx.push_back(d);
        vals.push_back(w);
      }
    }
    out.add(docs_[slot].label, idx.data(), vals.data(), idx.size());
  }
  return out;
}

SparseIndex SparseIndex::compacted() const {
  std::shared_lock lock(lock_);
  return compacted_locked();
}

void SparseIndex::save(const std::string& path) const {
  std::shared_lock lock(lock_);
  SparseIndex compact = compacted_locked();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("could not open sparse index file for writing: " + path);
  out.write(kMagic, sizeof(kMagic));
  write_pod(out, kVersion);
  write_pod(out, static_cast<std::uint64_t>(compact.docs_.size()));
  write_pod(out, static_cast<std::uint64_t>(compact.lists_.size()));
  for (const Doc& d : compact.docs_) {
    write_pod(out, d.label);
  }
  for (const auto& [dim, list] : compact.lists_) {
    write_pod(out, dim);
    write_pod(out, static_cast<std::uint64_t>(list.postings.size()));
    for (const Posting& p : list.postings) {
      write_pod(out, p.doc);
      write_pod(out, p.weight);
    }
  }
  if (!out) throw std::runtime_error("failed while writing sparse index: " + path);
}

SparseIndex SparseIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("could not open sparse index file: " + path);
  const std::streamoff end_off = in.tellg();
  if (end_off < 28) throw std::runtime_error("not an epzero sparse index file: " + path);
  const std::uint64_t file_bytes = static_cast<std::uint64_t>(end_off);
  in.seekg(0, std::ios::beg);

  char magic[8]{};
  if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error("not an epzero sparse index file: " + path);
  }
  const auto version = read_pod<std::uint32_t>(in);
  if (version != kVersion) throw std::runtime_error("unsupported sparse index version");
  const auto num_docs = read_pod<std::uint64_t>(in);
  const auto num_dims = read_pod<std::uint64_t>(in);
  if (num_docs > kMaxDocs || num_dims > kMaxPostings || num_docs > file_bytes / 8u || num_dims > file_bytes / 12u) {
    throw std::runtime_error("sparse index header exceeds limits");
  }

  SparseIndex out;
  out.docs_.resize(static_cast<std::size_t>(num_docs));
  out.slot_of_.reserve(static_cast<std::size_t>(num_docs));
  for (std::uint64_t i = 0; i < num_docs; ++i) {
    const auto label = read_pod<std::uint64_t>(in);
    out.docs_[i].label = label;
    out.docs_[i].live = true;
    if (!out.slot_of_.emplace(label, static_cast<std::uint32_t>(i)).second) {
      throw std::runtime_error("sparse index file has duplicate label");
    }
  }
  out.live_ = static_cast<std::size_t>(num_docs);

  std::vector<std::uint8_t> doc_has_neg(static_cast<std::size_t>(num_docs), 0);
  std::uint64_t total_postings = 0;
  for (std::uint64_t d = 0; d < num_dims; ++d) {
    const auto dim = read_pod<std::uint32_t>(in);
    const auto count = read_pod<std::uint64_t>(in);
    if (count > num_docs || total_postings + count > kMaxPostings) {
      throw std::runtime_error("sparse index posting list exceeds limits");
    }
    total_postings += count;
    PostingList list;
    list.postings.reserve(static_cast<std::size_t>(count));
    std::uint32_t prev_doc = 0;
    for (std::uint64_t j = 0; j < count; ++j) {
      const auto slot = read_pod<std::uint32_t>(in);
      const auto weight = read_pod<float>(in);
      if (slot >= num_docs || !std::isfinite(weight) || (j > 0 && slot <= prev_doc)) {
        throw std::runtime_error("sparse index posting is corrupt");
      }
      prev_doc = slot;
      const std::size_t idx = list.postings.size();
      list.postings.push_back(Posting{slot, weight});
      const std::size_t block = idx / kBlockSize;
      if (block == list.block_max.size()) {
        list.block_max.push_back(weight > 0.0f ? weight : 0.0f);
        list.block_last_doc.push_back(slot);
      } else {
        if (weight > list.block_max[block]) list.block_max[block] = weight;
        list.block_last_doc[block] = slot;
      }
      if (weight > list.max_weight) list.max_weight = weight;
      if (weight < 0.0f) {
        list.has_negative = true;
        doc_has_neg[slot] = 1;
      }
      out.docs_[slot].dims.push_back(dim);
    }
    out.lists_.emplace(dim, std::move(list));
  }
  for (std::uint8_t neg : doc_has_neg) {
    if (neg) ++out.negative_docs_;
  }
  return out;
}

}  // namespace epzero
