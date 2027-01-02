#include "epzero/binary.h"
#include "epzero/parallel.h"
#include "visited_pool.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>

namespace epzero {
namespace {

constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'B', 'I', 'N', 'X'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kMaxElements = 100'000'000ull;
constexpr std::uint64_t kMaxBits = 1'048'576ull;

void check_batch_size(std::size_t n, std::size_t width) {
  if (n > kMaxElements || n > std::numeric_limits<std::size_t>::max() / width)
    throw std::length_error("binary batch exceeds element limit");
}

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream& in) {
  T value{};
  if (!in.read(reinterpret_cast<char*>(&value), sizeof(T))) {
    throw std::runtime_error("binary index file is truncated");
  }
  return value;
}

}  // namespace

std::uint32_t BinaryIndex::hamming_words(const std::uint64_t* a, const std::uint64_t* b, std::size_t words) noexcept {
  std::uint32_t d = 0;
  std::size_t i = 0;
  for (; i + 4 <= words; i += 4) {
    d += static_cast<std::uint32_t>(std::popcount(a[i] ^ b[i]));
    d += static_cast<std::uint32_t>(std::popcount(a[i + 1] ^ b[i + 1]));
    d += static_cast<std::uint32_t>(std::popcount(a[i + 2] ^ b[i + 2]));
    d += static_cast<std::uint32_t>(std::popcount(a[i + 3] ^ b[i + 3]));
  }
  for (; i < words; ++i) {
    d += static_cast<std::uint32_t>(std::popcount(a[i] ^ b[i]));
  }
  return d;
}

BinaryIndex::BinaryIndex(BinaryParams params) : params_(params), rng_(params.seed) {
  if (params_.dim_bits == 0 || params_.dim_bits > kMaxBits) {
    throw std::invalid_argument("BinaryIndex dim_bits must be in [1, 1048576]");
  }
  if (params_.M < 2 || params_.M > 256) {
    throw std::invalid_argument("BinaryIndex M must be in [2, 256]");
  }
  if (!params_.ef_construction) throw std::invalid_argument("BinaryIndex ef_construction must be positive");
  words_ = (params_.dim_bits + 63) / 64;
  const std::size_t rem = params_.dim_bits % 64;
  tail_mask_ = rem == 0 ? ~std::uint64_t{0} : ((std::uint64_t{1} << rem) - 1);
  level_mult_ = 1.0 / std::log(static_cast<double>(params_.M));
}

BinaryIndex::BinaryIndex(BinaryIndex&& other) noexcept
    : params_(other.params_),
      words_(other.words_),
      tail_mask_(other.tail_mask_),
      level_mult_(other.level_mult_),
      rng_(other.rng_), filter_identity_(std::move(other.filter_identity_)) {
  std::unique_lock lock(other.lock_);
  data_ = std::move(other.data_);
  labels_ = std::move(other.labels_);
  deleted_ = std::move(other.deleted_);
  links_ = std::move(other.links_);
  slot_of_ = std::move(other.slot_of_);
  entry_point_ = other.entry_point_;
  max_level_ = other.max_level_;
  has_entry_ = other.has_entry_;
  live_ = other.live_;
  other.has_entry_ = false;
  other.live_ = 0;
}

BinaryIndex& BinaryIndex::operator=(BinaryIndex&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(lock_, other.lock_);
    params_ = other.params_;
    words_ = other.words_;
    tail_mask_ = other.tail_mask_;
    level_mult_ = other.level_mult_;
    rng_ = other.rng_;
    filter_identity_ = std::move(other.filter_identity_);
    data_ = std::move(other.data_);
    labels_ = std::move(other.labels_);
    deleted_ = std::move(other.deleted_);
    links_ = std::move(other.links_);
    slot_of_ = std::move(other.slot_of_);
    entry_point_ = other.entry_point_;
    max_level_ = other.max_level_;
    has_entry_ = other.has_entry_;
    live_ = other.live_;
    other.has_entry_ = false;
    other.live_ = 0;
  }
  return *this;
}

std::uint32_t BinaryIndex::sample_level() {
  std::uniform_real_distribution<double> dist(1e-12, 1.0);
  const double r = -std::log(dist(rng_)) * level_mult_;
  return static_cast<std::uint32_t>(std::min(r, 16.0));
}

void BinaryIndex::pack_bytes(const std::uint8_t* packed_bytes, std::size_t byte_len, std::uint64_t* dst) const {
  const std::size_t expected = byte_size();
  if (byte_len != expected || packed_bytes == nullptr) {
    throw std::invalid_argument("packed binary vector length mismatch");
  }
  std::fill(dst, dst + words_, std::uint64_t{0});
  std::memcpy(dst, packed_bytes, expected);
  dst[words_ - 1] &= tail_mask_;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> BinaryIndex::search_layer_locked(const std::uint64_t* q,
                                                                                      std::uint32_t entry,
                                                                                      std::size_t ef,
                                                                                      std::size_t level) const {
  // Returns (distance, slot) sorted ascending by distance, at most ef entries.
  using Pair = std::pair<std::uint32_t, std::uint32_t>;
  // A full byte array per graph layer made repeated insertion quadratic.
  // This search is synchronous and never nested. Reuse one set per worker,
  // growing geometrically and clearing only marks from the last traversal.
  thread_local std::unique_ptr<detail::VisitedList> visited;
  thread_local std::size_t capacity = 0;
  if (labels_.size() > capacity) {
    const auto next = std::max<std::size_t>(1024, std::max(labels_.size(), capacity * 2));
    visited = std::make_unique<detail::VisitedList>(next);
    capacity = next;
  }
  visited->reset();
  visited->test_and_set(entry);

  const std::uint32_t d0 = hamming_words(q, data_.data() + static_cast<std::size_t>(entry) * words_, words_);
  std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
  std::priority_queue<Pair> best;  // max-heap by distance (live nodes only)
  candidates.emplace(d0, entry);
  if (!deleted_[entry]) best.emplace(d0, entry);

  while (!candidates.empty()) {
    const auto [cd, u] = candidates.top();
    candidates.pop();
    if (best.size() >= ef && cd > best.top().first) break;
    if (level >= links_[u].size()) continue;
    for (std::uint32_t v : links_[u][level]) {
      if (visited->test_and_set(v)) continue;
      const std::uint32_t dv = hamming_words(q, data_.data() + static_cast<std::size_t>(v) * words_, words_);
      if (best.size() < ef || dv < best.top().first) {
        candidates.emplace(dv, v);
        if (!deleted_[v]) {
          best.emplace(dv, v);
          if (best.size() > ef) best.pop();
        }
      }
    }
  }

  std::vector<Pair> out;
  out.reserve(best.size());
  while (!best.empty()) {
    out.push_back(best.top());
    best.pop();
  }
  std::reverse(out.begin(), out.end());
  return out;
}

void BinaryIndex::add_words_locked(std::uint64_t label, const std::uint64_t* words) {
  // The snapshot reader enforces this limit on physical slots, including
  // tombstones. Reject before retiring an existing value.
  if (labels_.size() >= kMaxElements)
    throw std::length_error("binary index slot limit reached; compact or shard before adding");
  if (const auto it = slot_of_.find(label); it != slot_of_.end()) {
    deleted_[it->second] = 1;
    slot_of_.erase(it);
    --live_;
  }
  const auto slot = static_cast<std::uint32_t>(labels_.size());
  const std::uint32_t level = sample_level();

  data_.insert(data_.end(), words, words + words_);
  labels_.push_back(label);
  deleted_.push_back(0);
  links_.emplace_back(level + 1);
  slot_of_.emplace(label, slot);
  ++live_;

  if (!has_entry_) {
    entry_point_ = slot;
    max_level_ = level;
    has_entry_ = true;
    return;
  }

  const std::uint64_t* q = data_.data() + static_cast<std::size_t>(slot) * words_;
  std::uint32_t cur = entry_point_;
  std::uint32_t cur_dist = hamming_words(q, data_.data() + static_cast<std::size_t>(cur) * words_, words_);

  for (std::uint32_t l = max_level_; l > level; --l) {
    bool improved = true;
    while (improved) {
      improved = false;
      if (l >= links_[cur].size()) break;
      for (std::uint32_t nb : links_[cur][l]) {
        const std::uint32_t d = hamming_words(q, data_.data() + static_cast<std::size_t>(nb) * words_, words_);
        if (d < cur_dist) {
          cur_dist = d;
          cur = nb;
          improved = true;
        }
      }
    }
  }

  const std::uint32_t top = std::min(level, max_level_);
  for (std::int64_t l = static_cast<std::int64_t>(top); l >= 0; --l) {
    const auto ul = static_cast<std::size_t>(l);
    const std::size_t max_m = ul == 0 ? params_.M * 2 : params_.M;
    auto cands = search_layer_locked(q, cur, params_.ef_construction, ul);
    if (!cands.empty()) cur = cands.front().second;

    // Select diverse neighbors (HNSW heuristic).
    std::vector<std::uint32_t> selected;
    selected.reserve(max_m);
    for (const auto& [dist_c, cand] : cands) {
      if (cand == slot) continue;
      const std::uint64_t* vc = data_.data() + static_cast<std::size_t>(cand) * words_;
      bool ok = true;
      for (std::uint32_t s : selected) {
        if (hamming_words(vc, data_.data() + static_cast<std::size_t>(s) * words_, words_) < dist_c) {
          ok = false;
          break;
        }
      }
      if (ok) {
        selected.push_back(cand);
        if (selected.size() >= max_m) break;
      }
    }
    if (selected.size() < max_m) {
      for (const auto& [dist_c, cand] : cands) {
        if (cand == slot) continue;
        if (std::find(selected.begin(), selected.end(), cand) == selected.end()) {
          selected.push_back(cand);
          if (selected.size() >= max_m) break;
        }
      }
    }

    links_[slot][ul] = selected;
    for (std::uint32_t nb : selected) {
      auto& nb_links = links_[nb][ul];
      nb_links.push_back(slot);
      if (nb_links.size() > max_m) {
        const std::uint64_t* vnb = data_.data() + static_cast<std::size_t>(nb) * words_;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> scored;
        scored.reserve(nb_links.size());
        for (std::uint32_t x : nb_links) {
          scored.emplace_back(hamming_words(vnb, data_.data() + static_cast<std::size_t>(x) * words_, words_), x);
        }
        std::sort(scored.begin(), scored.end());
        nb_links.clear();
        for (std::size_t i = 0; i < max_m && i < scored.size(); ++i) {
          nb_links.push_back(scored[i].second);
        }
      }
    }
  }

  if (level > max_level_) {
    entry_point_ = slot;
    max_level_ = level;
  }
}

void BinaryIndex::add_bits(std::uint64_t label, const std::uint8_t* packed_bytes, std::size_t byte_len) {
  std::vector<std::uint64_t> buf(words_, 0);
  pack_bytes(packed_bytes, byte_len, buf.data());
  std::unique_lock lock(lock_);
  add_words_locked(label, buf.data());
}

void BinaryIndex::add_float(std::uint64_t label, const float* vec, std::size_t dim) {
  if (dim != params_.dim_bits || vec == nullptr) {
    throw std::invalid_argument("BinaryIndex::add_float dim mismatch");
  }
  std::vector<std::uint64_t> buf(words_, 0);
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(vec[i])) throw std::invalid_argument("float vector values must be finite");
    if (vec[i] > 0.0f) buf[i >> 6] |= (std::uint64_t{1} << (i & 63));
  }
  std::unique_lock lock(lock_);
  add_words_locked(label, buf.data());
}

void BinaryIndex::add_int8(std::uint64_t label, const std::int8_t* vec, std::size_t dim) {
  if (dim != params_.dim_bits || vec == nullptr) {
    throw std::invalid_argument("BinaryIndex::add_int8 dim mismatch");
  }
  std::vector<std::uint64_t> buf(words_, 0);
  for (std::size_t i = 0; i < dim; ++i) {
    if (vec[i] > 0) buf[i >> 6] |= (std::uint64_t{1} << (i & 63));
  }
  std::unique_lock lock(lock_);
  add_words_locked(label, buf.data());
}

void BinaryIndex::reserve_batch_locked(std::size_t count) {
  if (count > kMaxElements - labels_.size())
    throw std::length_error("binary index slot limit reached; compact or shard before adding");
  const auto need = labels_.size() + count;
  if (need <= labels_.capacity()) return;
  // Reserving exactly one more batch recopied the entire corpus every time.
  const auto capacity = std::min<std::size_t>(kMaxElements, std::max(need, labels_.size() + labels_.size() / 4));
  if (capacity > data_.max_size() / words_) throw std::length_error("binary batch exceeds storage limit");
  data_.reserve(capacity * words_);
  deleted_.reserve(capacity);
  links_.reserve(capacity);
  slot_of_.reserve(capacity);
  labels_.reserve(capacity);
}

void BinaryIndex::insert_batch(const std::uint64_t* labels, const std::uint64_t* packed, std::size_t n) {
  std::unique_lock lock(lock_);
  reserve_batch_locked(n);
  // A live count can already be an occupied label after a deletion, a
  // compaction or an explicit insert. Allocate in the same lock as the write.
  std::uint64_t next = labels_.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (!labels) {
      while (slot_of_.contains(next)) ++next;
    }
    add_words_locked(labels ? labels[i] : next++, packed + i * words_);
  }
}

void BinaryIndex::add_batch_bits(const std::uint64_t* labels, const std::uint8_t* packed_bytes, std::size_t n,
                                 std::size_t threads) {
  if (n == 0) return;
  if (packed_bytes == nullptr) {
    throw std::invalid_argument("BinaryIndex::add_batch_bits requires non-null inputs");
  }
  const std::size_t bs = byte_size();
  check_batch_size(n, bs);
  std::vector<std::uint64_t> all_words(n * words_, 0);
  parallel_for(0, n, threads, [&](std::size_t i) {
    pack_bytes(packed_bytes + i * bs, bs, all_words.data() + i * words_);
  });
  insert_batch(labels, all_words.data(), n);
}

void BinaryIndex::add_batch_float(const std::uint64_t* labels, const float* vecs, std::size_t n, std::size_t threads) {
  if (n == 0) return;
  if (vecs == nullptr) {
    throw std::invalid_argument("BinaryIndex::add_batch_float requires non-null inputs");
  }
  const std::size_t d = params_.dim_bits;
  check_batch_size(n, d);
  for (std::size_t i = 0; i < n * d; ++i) {
    if (!std::isfinite(vecs[i])) throw std::invalid_argument("float vector values must be finite");
  }
  std::vector<std::uint64_t> all_words(n * words_, 0);
  parallel_for(0, n, threads, [&](std::size_t row) {
    const float* v = vecs + row * d;
    std::uint64_t* dst = all_words.data() + row * words_;
    for (std::size_t i = 0; i < d; ++i) {
      if (v[i] > 0.0f) dst[i >> 6] |= (std::uint64_t{1} << (i & 63));
    }
  });
  insert_batch(labels, all_words.data(), n);
}

void BinaryIndex::add_batch_int8(const std::uint64_t* labels, const std::int8_t* vecs, std::size_t n,
                                 std::size_t threads) {
  if (n == 0) return;
  if (vecs == nullptr) {
    throw std::invalid_argument("BinaryIndex::add_batch_int8 requires non-null inputs");
  }
  const std::size_t d = params_.dim_bits;
  check_batch_size(n, d);
  std::vector<std::uint64_t> all_words(n * words_, 0);
  parallel_for(0, n, threads, [&](std::size_t row) {
    const std::int8_t* v = vecs + row * d;
    std::uint64_t* dst = all_words.data() + row * words_;
    for (std::size_t i = 0; i < d; ++i) {
      if (v[i] > 0) dst[i >> 6] |= (std::uint64_t{1} << (i & 63));
    }
  });
  insert_batch(labels, all_words.data(), n);
}

bool BinaryIndex::remove(std::uint64_t label) {
  std::unique_lock lock(lock_);
  const auto it = slot_of_.find(label);
  if (it == slot_of_.end()) return false;
  deleted_[it->second] = 1;
  slot_of_.erase(it);
  --live_;
  return true;
}

BinaryIndex::Filter BinaryIndex::make_filter(const std::uint64_t* labels, std::size_t n) const {
  std::shared_lock lock(lock_);
  return make_filter_locked(labels, n);
}

BinaryIndex::Filter BinaryIndex::make_filter_locked(const std::uint64_t* allowed_labels,
                                                    std::size_t allowed_count) const {
  if (allowed_count && !allowed_labels) throw std::invalid_argument("missing filter labels");
  Filter result;
  result.owner = filter_identity_;
  // Resolve small tenant lists directly. For broad filters, use one bit per
  // slot, counting unique live labels while building the membership set.
  if (allowed_count) {
    auto& sparse = result.sparse;
    auto& mask = result.mask;
    auto& eligible = result.eligible;
    const bool small = allowed_count <= 4096 || allowed_count <= labels_.size() / 128;
    if (small) sparse.reserve(allowed_count);
    else mask.resize((labels_.size() + 63) / 64);
    for (std::size_t i = 0; i < allowed_count; ++i) {
      const auto it = slot_of_.find(allowed_labels[i]);
      if (it == slot_of_.end()) continue;
      const auto slot = it->second;
      if (small) {
        sparse.push_back(slot);
      } else {
        auto& word = mask[slot >> 6];
        const auto bit = std::uint64_t{1} << (slot & 63);
        if (!(word & bit)) ++eligible;
        word |= bit;
      }
    }
    if (small) {
      std::sort(sparse.begin(), sparse.end());
      sparse.erase(std::unique(sparse.begin(), sparse.end()), sparse.end());
      eligible = sparse.size();
    }
  }
  return result;
}

std::vector<SearchResult> BinaryIndex::search_words_locked(const std::uint64_t* q, std::size_t k,
                                                           std::size_t ef, const Filter* filter) const {
  if (filter && (!filter->owner || filter->owner != filter_identity_))
    throw std::invalid_argument("binary filter belongs to a different index");
  const auto eligible = filter ? filter->eligible : live_;
  if (!k || !eligible || !live_ || !has_entry_) return {};
  k = std::min(k, eligible);
  auto exact = [&] {
    // Bound scratch by k, including on an underfilled graph search. Hamming
    // distance ties are frequent, so use the external label as tie breaker.
    std::priority_queue<std::pair<std::uint32_t, std::uint64_t>> best;
    auto score = [&](std::size_t slot) {
      if (deleted_[slot]) return;
      const auto d = hamming_words(q, data_.data() + slot * words_, words_);
      const auto hit = std::make_pair(d, labels_[slot]);
      if (best.size() == k && hit >= best.top()) return;
      if (best.size() == k) best.pop();
      best.push(hit);
    };
    if (filter && !filter->sparse.empty()) {
      for (auto slot : filter->sparse) score(slot);
    } else if (filter) {
      const auto& mask = filter->mask;
      for (std::size_t w = 0; w < mask.size(); ++w)
        for (auto bits = mask[w]; bits; bits &= bits - 1) score(w * 64 + std::countr_zero(bits));
    } else {
      for (const auto& item : slot_of_) score(item.second);
    }
    std::vector<SearchResult> result(best.size());
    for (auto i = best.size(); i-- > 0;) {
      result[i] = {best.top().second, static_cast<float>(best.top().first)};
      best.pop();
    }
    return result;
  };
  if (live_ <= 1024 || (filter && (eligible <= 4096 || eligible <= labels_.size() / 10)))
    return exact();

  std::uint32_t cur = entry_point_;
  std::uint32_t cur_dist = hamming_words(q, data_.data() + static_cast<std::size_t>(cur) * words_, words_);
  for (std::uint32_t l = max_level_; l > 0; --l) {
    bool improved = true;
    while (improved) {
      improved = false;
      if (l >= links_[cur].size()) break;
      for (std::uint32_t nb : links_[cur][l]) {
        const std::uint32_t d = hamming_words(q, data_.data() + static_cast<std::size_t>(nb) * words_, words_);
        if (d < cur_dist) {
          cur_dist = d;
          cur = nb;
          improved = true;
        }
      }
    }
  }

  const std::size_t beam = std::max(ef, filter ? k * 4 : k);
  auto cands = search_layer_locked(q, cur, beam, 0);
  std::vector<SearchResult> results;
  results.reserve(k);
  for (const auto& [dist, slot] : cands) {
    if (deleted_[slot]) continue;
    if (filter && ((slot >> 6) >= filter->mask.size() ||
                   !(filter->mask[slot >> 6] & (std::uint64_t{1} << (slot & 63))))) continue;
    results.push_back(SearchResult{labels_[slot], static_cast<float>(dist)});
    if (results.size() >= k) break;
  }
  // A broad filter can still exclude every neighbor near the query.
  if (filter && results.size() < k) return exact();
  return results;
}

std::vector<SearchResult> BinaryIndex::search_bits(const std::uint8_t* packed_bytes, std::size_t byte_len,
                                                   std::size_t k, std::size_t ef, const Filter* filter) const {
  std::vector<std::uint64_t> buf(words_, 0);
  pack_bytes(packed_bytes, byte_len, buf.data());
  std::shared_lock lock(lock_);
  return search_words_locked(buf.data(), k, ef, filter);
}

std::vector<SearchResult> BinaryIndex::search_float(const float* query, std::size_t dim, std::size_t k,
                                                    std::size_t ef, const Filter* filter) const {
  if (dim != params_.dim_bits || query == nullptr) {
    throw std::invalid_argument("BinaryIndex::search_float dim mismatch");
  }
  std::vector<std::uint64_t> buf(words_, 0);
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(query[i])) throw std::invalid_argument("query values must be finite");
    if (query[i] > 0.0f) buf[i >> 6] |= (std::uint64_t{1} << (i & 63));
  }
  std::shared_lock lock(lock_);
  return search_words_locked(buf.data(), k, ef, filter);
}

std::vector<SearchResult> BinaryIndex::search_filtered_bits(const std::uint8_t* packed_bytes, std::size_t byte_len,
                                                            std::size_t k, const std::uint64_t* allowed_labels,
                                                            std::size_t allowed_count, std::size_t ef) const {
  if (allowed_count == 0) return {};
  if (allowed_labels == nullptr) throw std::invalid_argument("allowed_labels must be non-null");
  std::vector<std::uint64_t> buf(words_, 0);
  pack_bytes(packed_bytes, byte_len, buf.data());
  std::shared_lock lock(lock_);
  const auto filter = make_filter_locked(allowed_labels, allowed_count);
  return search_words_locked(buf.data(), k, ef, &filter);
}

std::vector<SearchResult> BinaryIndex::search_filtered_float(const float* query, std::size_t dim, std::size_t k,
                                                             const std::uint64_t* allowed_labels,
                                                             std::size_t allowed_count, std::size_t ef) const {
  if (dim != params_.dim_bits || query == nullptr) {
    throw std::invalid_argument("BinaryIndex::search_filtered_float dim mismatch");
  }
  if (allowed_count == 0) return {};
  if (allowed_labels == nullptr) throw std::invalid_argument("allowed_labels must be non-null");
  std::vector<std::uint64_t> buf(words_, 0);
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(query[i])) throw std::invalid_argument("query values must be finite");
    if (query[i] > 0.0f) buf[i >> 6] |= (std::uint64_t{1} << (i & 63));
  }
  std::shared_lock lock(lock_);
  const auto filter = make_filter_locked(allowed_labels, allowed_count);
  return search_words_locked(buf.data(), k, ef, &filter);
}

BinaryIndex BinaryIndex::compacted() const {
  std::shared_lock lock(lock_);
  BinaryIndex out(params_);
  out.data_.reserve(live_ * words_);
  out.labels_.reserve(live_);
  out.deleted_.reserve(live_);
  out.links_.reserve(live_);
  out.slot_of_.reserve(live_);
  for (std::size_t i = 0; i < labels_.size(); ++i) {
    if (deleted_[i]) continue;
    out.add_words_locked(labels_[i], data_.data() + i * words_);
  }
  return out;
}

std::size_t BinaryIndex::size() const {
  std::shared_lock lock(lock_);
  return live_;
}

std::size_t BinaryIndex::deleted_count() const {
  std::shared_lock lock(lock_);
  return labels_.size() - live_;
}

bool BinaryIndex::contains(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  return slot_of_.contains(label);
}

void BinaryIndex::save(const std::string& path) const {
  std::shared_lock lock(lock_);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("could not open binary index for writing: " + path);
  out.write(kMagic, sizeof(kMagic));
  write_pod(out, kVersion);
  write_pod(out, static_cast<std::uint64_t>(params_.dim_bits));
  write_pod(out, static_cast<std::uint64_t>(params_.M));
  write_pod(out, static_cast<std::uint64_t>(params_.ef_construction));
  write_pod(out, params_.seed);
  write_pod(out, static_cast<std::uint64_t>(labels_.size()));
  write_pod(out, entry_point_);
  write_pod(out, max_level_);
  write_pod(out, static_cast<std::uint8_t>(has_entry_ ? 1 : 0));

  if (!data_.empty()) {
    out.write(reinterpret_cast<const char*>(data_.data()), static_cast<std::streamsize>(data_.size() * sizeof(std::uint64_t)));
    out.write(reinterpret_cast<const char*>(labels_.data()), static_cast<std::streamsize>(labels_.size() * sizeof(std::uint64_t)));
    out.write(reinterpret_cast<const char*>(deleted_.data()), static_cast<std::streamsize>(deleted_.size()));
  }
  for (const auto& node_layers : links_) {
    write_pod(out, static_cast<std::uint32_t>(node_layers.size()));
    for (const auto& adj : node_layers) {
      write_pod(out, static_cast<std::uint32_t>(adj.size()));
      if (!adj.empty()) {
        out.write(reinterpret_cast<const char*>(adj.data()), static_cast<std::streamsize>(adj.size() * sizeof(std::uint32_t)));
      }
    }
  }
  out.close();  // Report errors flushing the final buffered block, including ENOSPC.
  if (!out) throw std::runtime_error("failed writing binary index: " + path);
}

BinaryIndex BinaryIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("could not open binary index: " + path);
  const std::streamoff end_off = in.tellg();
  if (end_off < 61) throw std::runtime_error("not an epzero binary index file: " + path);
  const std::uint64_t file_bytes = static_cast<std::uint64_t>(end_off);
  in.seekg(0, std::ios::beg);

  char magic[8]{};
  if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error("not an epzero binary index file: " + path);
  }
  if (read_pod<std::uint32_t>(in) != kVersion) throw std::runtime_error("unsupported binary index version");
  BinaryParams p;
  p.dim_bits = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
  if (p.dim_bits == 0 || p.dim_bits > kMaxBits) throw std::runtime_error("invalid dim_bits in binary index");
  p.M = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
  p.ef_construction = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
  p.seed = read_pod<std::uint64_t>(in);
  const auto n = read_pod<std::uint64_t>(in);
  const std::uint64_t words = (static_cast<std::uint64_t>(p.dim_bits) + 63u) / 64u;
  const std::uint64_t min_elem_bytes = words * sizeof(std::uint64_t) + sizeof(std::uint64_t) + 1u + 4u;
  if (n > kMaxElements || n > file_bytes / min_elem_bytes) {
    throw std::runtime_error("binary index exceeds element limit");
  }

  BinaryIndex idx(p);
  idx.entry_point_ = read_pod<std::uint32_t>(in);
  idx.max_level_ = read_pod<std::uint32_t>(in);
  idx.has_entry_ = read_pod<std::uint8_t>(in) != 0;
  if (n == 0) {
    idx.has_entry_ = false;
    return idx;
  }
  if (idx.has_entry_ && idx.entry_point_ >= n) throw std::runtime_error("binary index entry point out of bounds");

  idx.data_.resize(static_cast<std::size_t>(n) * idx.words_);
  idx.labels_.resize(static_cast<std::size_t>(n));
  idx.deleted_.resize(static_cast<std::size_t>(n));
  if (!in.read(reinterpret_cast<char*>(idx.data_.data()), static_cast<std::streamsize>(idx.data_.size() * sizeof(std::uint64_t))) ||
      !in.read(reinterpret_cast<char*>(idx.labels_.data()), static_cast<std::streamsize>(idx.labels_.size() * sizeof(std::uint64_t))) ||
      !in.read(reinterpret_cast<char*>(idx.deleted_.data()), static_cast<std::streamsize>(idx.deleted_.size()))) {
    throw std::runtime_error("binary index data truncated");
  }
  idx.links_.resize(static_cast<std::size_t>(n));
  for (std::uint64_t i = 0; i < n; ++i) {
    if (!idx.deleted_[i]) {
      idx.slot_of_.emplace(idx.labels_[i], static_cast<std::uint32_t>(i));
      ++idx.live_;
    }
    const auto num_layers = read_pod<std::uint32_t>(in);
    if (num_layers > 32) throw std::runtime_error("binary index layer count corrupt");
    idx.links_[i].resize(num_layers);
    for (std::uint32_t l = 0; l < num_layers; ++l) {
      const auto deg = read_pod<std::uint32_t>(in);
      if (deg > p.M * 4) throw std::runtime_error("binary index degree corrupt");
      idx.links_[i][l].resize(deg);
      if (deg > 0 && !in.read(reinterpret_cast<char*>(idx.links_[i][l].data()),
                              static_cast<std::streamsize>(deg * sizeof(std::uint32_t)))) {
        throw std::runtime_error("binary index links truncated");
      }
      for (std::uint32_t nb : idx.links_[i][l]) {
        if (nb >= n) throw std::runtime_error("binary index link out of bounds");
      }
    }
  }
  return idx;
}

}  // namespace epzero
