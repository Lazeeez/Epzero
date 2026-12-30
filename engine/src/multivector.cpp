#include "epzero/multivector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace epzero {
namespace {

constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'M', 'V', 'E', 'C'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kMaxDocs = 50'000'000ull;
constexpr std::uint64_t kMaxTokensPerDoc = 1'000'000ull;
constexpr std::uint64_t kMaxDim = 65536ull;

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream& in) {
  T value{};
  if (!in.read(reinterpret_cast<char*>(&value), sizeof(T))) {
    throw std::runtime_error("multivector index file is truncated");
  }
  return value;
}

float l2_norm(const float* v, std::size_t dim) noexcept {
  float s = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) s += v[i] * v[i];
  return std::sqrt(s);
}

void normalize_into(const float* src, float* dst, std::size_t dim) noexcept {
  const float n = l2_norm(src, dim);
  const float inv = n > 0.0f ? 1.0f / n : 0.0f;
  for (std::size_t i = 0; i < dim; ++i) dst[i] = src[i] * inv;
}

struct TopKEntry {
  float score;
  std::uint64_t label;
  bool operator>(const TopKEntry& o) const noexcept {
    if (score != o.score) return score > o.score;
    return label < o.label;
  }
};

}  // namespace

MultiVectorIndex::MultiVectorIndex(MultiVectorOptions options) : options_(options) {
  if (options_.dim == 0 || options_.dim > kMaxDim) {
    throw std::invalid_argument("MultiVectorIndex dim must be in [1, 65536]");
  }
  if (options_.metric == Metric::L2) {
    throw std::invalid_argument("MultiVectorIndex supports Metric::Cosine or Metric::InnerProduct");
  }
  const SimdLevel simd = active_simd_level();
  ip_fn_ = get_distance_fn(Metric::InnerProduct, simd);
  ip_x4_fn_ = get_distance_x4_fn(Metric::InnerProduct, simd);
  sq8_dot_ = get_sq8_int_dot_fn(simd, options_.dim);
  sq8_dot_x4_ = get_sq8_int_dot_x4_fn(simd, options_.dim);
}

MultiVectorIndex::MultiVectorIndex(MultiVectorIndex&& other) noexcept
    : options_(other.options_),
      ip_fn_(other.ip_fn_),
      ip_x4_fn_(other.ip_x4_fn_),
      sq8_dot_(other.sq8_dot_),
      sq8_dot_x4_(other.sq8_dot_x4_) {
  std::unique_lock lock(other.lock_);
  docs_ = std::move(other.docs_);
  centroid_index_ = std::move(other.centroid_index_);
  total_tokens_ = other.total_tokens_;
  other.total_tokens_ = 0;
}

MultiVectorIndex& MultiVectorIndex::operator=(MultiVectorIndex&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(lock_, other.lock_);
    options_ = other.options_;
    ip_fn_ = other.ip_fn_;
    ip_x4_fn_ = other.ip_x4_fn_;
    sq8_dot_ = other.sq8_dot_;
    sq8_dot_x4_ = other.sq8_dot_x4_;
    docs_ = std::move(other.docs_);
    centroid_index_ = std::move(other.centroid_index_);
    total_tokens_ = other.total_tokens_;
    other.total_tokens_ = 0;
  }
  return *this;
}

void MultiVectorIndex::rebuild_centroid_index_locked() {
  if (docs_.size() < kCentroidHnswThreshold) {
    centroid_index_.reset();
    return;
  }
  HnswParams hp;
  hp.dim = options_.dim;
  hp.metric = options_.metric;
  hp.max_elements = std::max<std::size_t>(docs_.size() * 2, 1024);
  hp.M = 16;
  hp.ef_construction = 100;
  hp.seed = 42;
  auto idx = std::make_unique<HnswIndex>(hp);
  for (const auto& [lbl, doc] : docs_) {
    idx->add(lbl, doc.centroid.data());
  }
  centroid_index_ = std::move(idx);
}

void MultiVectorIndex::upsert_centroid_locked(std::uint64_t label, const float* centroid) {
  if (!centroid_index_) {
    if (docs_.size() >= kCentroidHnswThreshold) {
      rebuild_centroid_index_locked();
    }
    return;
  }
  if (centroid_index_->contains(label)) {
    centroid_index_->remove(label);
  }
  if (centroid_index_->size() >= centroid_index_->params().max_elements) {
    centroid_index_->reserve(std::max<std::size_t>(centroid_index_->params().max_elements * 2, docs_.size() + 1024));
  }
  centroid_index_->add(label, centroid);
}

void MultiVectorIndex::add(std::uint64_t label, const float* tokens, std::size_t n_tokens) {
  if (n_tokens == 0 || tokens == nullptr) {
    throw std::invalid_argument("MultiVectorIndex::add requires at least 1 token vector");
  }
  const std::size_t d = options_.dim;
  for (std::size_t i = 0; i < n_tokens * d; ++i) {
    if (!std::isfinite(tokens[i])) throw std::invalid_argument("token embeddings must be finite");
  }

  DocEntry entry;
  entry.label = label;
  entry.n_tokens = n_tokens;
  entry.centroid.assign(d, 0.0f);

  std::vector<float> tmp(d);
  if (!options_.quantize_sq8) {
    entry.fp32.resize(n_tokens * d);
    for (std::size_t t = 0; t < n_tokens; ++t) {
      const float* src = tokens + t * d;
      float* dst = entry.fp32.data() + t * d;
      if (options_.metric == Metric::Cosine) {
        normalize_into(src, dst, d);
      } else {
        std::memcpy(dst, src, d * sizeof(float));
      }
      for (std::size_t i = 0; i < d; ++i) entry.centroid[i] += dst[i];
    }
  } else {
    entry.sq8.resize(n_tokens * d);
    entry.scales.resize(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) {
      const float* src = tokens + t * d;
      if (options_.metric == Metric::Cosine) {
        normalize_into(src, tmp.data(), d);
      } else {
        std::memcpy(tmp.data(), src, d * sizeof(float));
      }
      float max_abs = 0.0f;
      for (std::size_t i = 0; i < d; ++i) {
        entry.centroid[i] += tmp[i];
        max_abs = std::max(max_abs, std::fabs(tmp[i]));
      }
      const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
      const float inv = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
      entry.scales[t] = scale;
      std::uint8_t* dst = entry.sq8.data() + t * d;
      for (std::size_t i = 0; i < d; ++i) {
        const int q = std::clamp(static_cast<int>(std::lround(tmp[i] * inv)), -127, 127);
        dst[i] = static_cast<std::uint8_t>(q + 128);
      }
    }
  }

  const float inv_n = 1.0f / static_cast<float>(n_tokens);
  for (float& c : entry.centroid) c *= inv_n;
  if (options_.metric == Metric::Cosine) {
    normalize_into(entry.centroid.data(), entry.centroid.data(), d);
  }

  std::unique_lock lock(lock_);
  if (const auto it = docs_.find(label); it != docs_.end()) {
    total_tokens_ -= it->second.n_tokens;
    it->second = std::move(entry);
    upsert_centroid_locked(label, it->second.centroid.data());
  } else {
    auto [ins, _] = docs_.emplace(label, std::move(entry));
    upsert_centroid_locked(label, ins->second.centroid.data());
  }
  total_tokens_ += n_tokens;
}

bool MultiVectorIndex::remove(std::uint64_t label) {
  std::unique_lock lock(lock_);
  const auto it = docs_.find(label);
  if (it == docs_.end()) return false;
  total_tokens_ -= it->second.n_tokens;
  docs_.erase(it);
  if (centroid_index_) {
    centroid_index_->remove(label);
    if (docs_.size() < kCentroidHnswThreshold / 2) {
      centroid_index_.reset();
    } else if (centroid_index_->deleted_count() >= 512 && centroid_index_->deleted_count() > centroid_index_->live_count()) {
      rebuild_centroid_index_locked();
    }
  }
  return true;
}

void MultiVectorIndex::prepare_queries(const float* query_tokens, std::size_t n_q, std::vector<float>& q_norm,
                                       std::vector<std::int8_t>& q_int8, std::vector<float>& q_scales,
                                       std::vector<float>& q_sums) const {
  const std::size_t d = options_.dim;
  q_norm.resize(n_q * d);
  for (std::size_t i = 0; i < n_q * d; ++i) {
    if (!std::isfinite(query_tokens[i])) throw std::invalid_argument("query token embeddings must be finite");
  }
  for (std::size_t q = 0; q < n_q; ++q) {
    const float* src = query_tokens + q * d;
    float* dst = q_norm.data() + q * d;
    if (options_.metric == Metric::Cosine) {
      normalize_into(src, dst, d);
    } else {
      std::memcpy(dst, src, d * sizeof(float));
    }
  }
  if (options_.quantize_sq8) {
    q_int8.resize(n_q * d);
    q_scales.resize(n_q);
    q_sums.resize(n_q);
    for (std::size_t q = 0; q < n_q; ++q) {
      const float* src = q_norm.data() + q * d;
      float max_abs = 0.0f;
      for (std::size_t i = 0; i < d; ++i) max_abs = std::max(max_abs, std::fabs(src[i]));
      const float scale = max_abs > 0.0f ? max_abs / static_cast<float>(kSq8IntWeightMax) : 1.0f;
      const float inv = max_abs > 0.0f ? static_cast<float>(kSq8IntWeightMax) / max_abs : 0.0f;
      q_scales[q] = scale;
      std::int32_t sum_w = 0;
      std::int8_t* dst = q_int8.data() + q * d;
      for (std::size_t i = 0; i < d; ++i) {
        const int w = std::clamp(static_cast<int>(std::lround(src[i] * inv)), -kSq8IntWeightMax, kSq8IntWeightMax);
        dst[i] = static_cast<std::int8_t>(w);
        sum_w += w;
      }
      q_sums[q] = static_cast<float>(sum_w) * 128.0f;
    }
  }
}

float MultiVectorIndex::maxsim_doc_locked(const DocEntry& doc, const float* q_tokens, std::size_t n_q,
                                          const std::int8_t* q_int8, const float* q_scales,
                                          const float* q_sums) const noexcept {
  const std::size_t d = options_.dim;
  const std::size_t m = doc.n_tokens;
  float total = 0.0f;

  if (!options_.quantize_sq8) {
    const float* base = doc.fp32.data();
    for (std::size_t qi = 0; qi < n_q; ++qi) {
      const float* q = q_tokens + qi * d;
      float best = -std::numeric_limits<float>::infinity();
      std::size_t t = 0;
      if (ip_x4_fn_) {
        for (; t + 4 <= m; t += 4) {
          float dist4[4];
          ip_x4_fn_(q, base + t * d, base + (t + 1) * d, base + (t + 2) * d, base + (t + 3) * d, d, dist4);
          // ip_x4_fn_ returns 1 - dot(q, b).
          best = std::max(best, 1.0f - dist4[0]);
          best = std::max(best, 1.0f - dist4[1]);
          best = std::max(best, 1.0f - dist4[2]);
          best = std::max(best, 1.0f - dist4[3]);
        }
      }
      for (; t < m; ++t) {
        const float dot = 1.0f - ip_fn_(q, base + t * d, d);
        if (dot > best) best = dot;
      }
      total += best;
    }
    return total;
  }

  // SQ8 token scoring: dot(q, d_t) ≈ q_scale * d_scale * (sum_i w_i * code_i - 128 * sum_i w_i).
  const std::uint8_t* base = doc.sq8.data();
  const float* d_scales = doc.scales.data();
  for (std::size_t qi = 0; qi < n_q; ++qi) {
    const std::int8_t* qw = q_int8 + qi * d;
    const float qs = q_scales[qi];
    const float qbias = q_sums[qi];
    float best = -std::numeric_limits<float>::infinity();
    std::size_t t = 0;
    if (sq8_dot_x4_) {
      for (; t + 4 <= m; t += 4) {
        std::int32_t dot4[4];
        sq8_dot_x4_(qw, base + t * d, base + (t + 1) * d, base + (t + 2) * d, base + (t + 3) * d, d, dot4);
        best = std::max(best, qs * d_scales[t] * (static_cast<float>(dot4[0]) - qbias));
        best = std::max(best, qs * d_scales[t + 1] * (static_cast<float>(dot4[1]) - qbias));
        best = std::max(best, qs * d_scales[t + 2] * (static_cast<float>(dot4[2]) - qbias));
        best = std::max(best, qs * d_scales[t + 3] * (static_cast<float>(dot4[3]) - qbias));
      }
    }
    for (; t < m; ++t) {
      std::int32_t raw = 0;
      if (sq8_dot_) {
        raw = sq8_dot_(qw, base + t * d, d);
      } else {
        const std::uint8_t* c = base + t * d;
        for (std::size_t i = 0; i < d; ++i) raw += static_cast<std::int32_t>(qw[i]) * static_cast<std::int32_t>(c[i]);
      }
      const float dot = qs * d_scales[t] * (static_cast<float>(raw) - qbias);
      if (dot > best) best = dot;
    }
    total += best;
  }
  return total;
}

float MultiVectorIndex::score(std::uint64_t label, const float* query_tokens, std::size_t n_query_tokens) const {
  if (n_query_tokens == 0 || query_tokens == nullptr) return 0.0f;
  std::vector<float> q_norm;
  std::vector<std::int8_t> q_int8;
  std::vector<float> q_scales;
  std::vector<float> q_sums;
  prepare_queries(query_tokens, n_query_tokens, q_norm, q_int8, q_scales, q_sums);

  std::shared_lock lock(lock_);
  const auto it = docs_.find(label);
  if (it == docs_.end()) return 0.0f;
  return maxsim_doc_locked(it->second, q_norm.data(), n_query_tokens, q_int8.data(), q_scales.data(), q_sums.data());
}

std::vector<SearchResult> MultiVectorIndex::search(const float* query_tokens, std::size_t n_query_tokens,
                                                   std::size_t k, std::size_t candidate_docs) const {
  if (k == 0 || n_query_tokens == 0 || query_tokens == nullptr) return {};
  std::vector<float> q_norm;
  std::vector<std::int8_t> q_int8;
  std::vector<float> q_scales;
  std::vector<float> q_sums;
  prepare_queries(query_tokens, n_query_tokens, q_norm, q_int8, q_scales, q_sums);

  std::shared_lock lock(lock_);
  if (docs_.empty()) return {};

  std::vector<const DocEntry*> candidates;
  if (candidate_docs > 0 && candidate_docs < docs_.size()) {
    // Stage 1: sublinear HNSW centroid search when corpus >= threshold, else flat centroid prefilter.
    const std::size_t d = options_.dim;
    std::vector<float> q_mean(d, 0.0f);
    for (std::size_t qi = 0; qi < n_query_tokens; ++qi) {
      for (std::size_t i = 0; i < d; ++i) q_mean[i] += q_norm[qi * d + i];
    }
    const std::size_t take = std::max(k, candidate_docs);
    if (centroid_index_) {
      if (options_.metric == Metric::Cosine) {
        normalize_into(q_mean.data(), q_mean.data(), d);
      }
      const SearchOptions sopt{.ef = std::max<std::size_t>(take * 2, 64)};
      const auto hits = centroid_index_->search(q_mean.data(), take, sopt);
      candidates.reserve(hits.size());
      for (const auto& h : hits) {
        if (const auto it = docs_.find(h.label); it != docs_.end()) {
          candidates.push_back(&it->second);
        }
      }
    } else {
      std::vector<std::pair<float, const DocEntry*>> coarse;
      coarse.reserve(docs_.size());
      for (const auto& [label, doc] : docs_) {
        const float s = 1.0f - ip_fn_(q_mean.data(), doc.centroid.data(), d);
        coarse.emplace_back(s, &doc);
      }
      if (take < coarse.size()) {
        std::nth_element(coarse.begin(), coarse.begin() + static_cast<std::ptrdiff_t>(take), coarse.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        coarse.resize(take);
      }
      candidates.reserve(coarse.size());
      for (const auto& [s, ptr] : coarse) candidates.push_back(ptr);
    }
  } else {
    candidates.reserve(docs_.size());
    for (const auto& [label, doc] : docs_) candidates.push_back(&doc);
  }

  std::priority_queue<TopKEntry, std::vector<TopKEntry>, std::greater<TopKEntry>> heap;
  for (const DocEntry* doc : candidates) {
    const float sc =
        maxsim_doc_locked(*doc, q_norm.data(), n_query_tokens, q_int8.data(), q_scales.data(), q_sums.data());
    if (heap.size() < k) {
      heap.push(TopKEntry{sc, doc->label});
    } else if (sc > heap.top().score || (sc == heap.top().score && doc->label < heap.top().label)) {
      heap.pop();
      heap.push(TopKEntry{sc, doc->label});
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

std::vector<SearchResult> MultiVectorIndex::search_filtered(const float* query_tokens, std::size_t n_query_tokens,
                                                            std::size_t k, const std::uint64_t* allowed_labels,
                                                            std::size_t allowed_count) const {
  if (k == 0 || n_query_tokens == 0 || query_tokens == nullptr || allowed_count == 0) return {};
  if (allowed_labels == nullptr) throw std::invalid_argument("allowed_labels must be non-null");
  std::vector<float> q_norm;
  std::vector<std::int8_t> q_int8;
  std::vector<float> q_scales;
  std::vector<float> q_sums;
  prepare_queries(query_tokens, n_query_tokens, q_norm, q_int8, q_scales, q_sums);

  std::shared_lock lock(lock_);
  std::priority_queue<TopKEntry, std::vector<TopKEntry>, std::greater<TopKEntry>> heap;
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(allowed_count);
  for (std::size_t i = 0; i < allowed_count; ++i) {
    const std::uint64_t lbl = allowed_labels[i];
    if (!seen.insert(lbl).second) continue;
    const auto it = docs_.find(lbl);
    if (it == docs_.end()) continue;
    const float sc =
        maxsim_doc_locked(it->second, q_norm.data(), n_query_tokens, q_int8.data(), q_scales.data(), q_sums.data());
    if (heap.size() < k) {
      heap.push(TopKEntry{sc, it->second.label});
    } else if (sc > heap.top().score || (sc == heap.top().score && it->second.label < heap.top().label)) {
      heap.pop();
      heap.push(TopKEntry{sc, it->second.label});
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

std::size_t MultiVectorIndex::size() const {
  std::shared_lock lock(lock_);
  return docs_.size();
}

std::size_t MultiVectorIndex::total_tokens() const {
  std::shared_lock lock(lock_);
  return total_tokens_;
}

std::vector<std::uint64_t> MultiVectorIndex::live_labels() const {
  std::shared_lock lock(lock_);
  std::vector<std::uint64_t> labels;
  labels.reserve(docs_.size());
  for (const auto& [label, doc] : docs_) labels.push_back(label);
  return labels;
}

bool MultiVectorIndex::contains(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  return docs_.contains(label);
}

bool MultiVectorIndex::has_centroid_index() const {
  std::shared_lock lock(lock_);
  return centroid_index_ != nullptr;
}

MultiVectorIndex MultiVectorIndex::compacted() const {
  std::shared_lock lock(lock_);
  MultiVectorIndex out(options_);
  out.docs_.reserve(docs_.size());
  for (const auto& [lbl, doc] : docs_) {
    out.docs_.emplace(lbl, doc);
    out.total_tokens_ += doc.n_tokens;
  }
  out.rebuild_centroid_index_locked();
  return out;
}

void MultiVectorIndex::save(const std::string& path) const {
  std::shared_lock lock(lock_);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("could not open multivector index for writing: " + path);
  out.write(kMagic, sizeof(kMagic));
  write_pod(out, kVersion);
  write_pod(out, static_cast<std::uint64_t>(options_.dim));
  write_pod(out, static_cast<std::uint8_t>(options_.metric));
  write_pod(out, static_cast<std::uint8_t>(options_.quantize_sq8 ? 1 : 0));
  write_pod(out, static_cast<std::uint64_t>(docs_.size()));

  for (const auto& [label, doc] : docs_) {
    write_pod(out, doc.label);
    write_pod(out, static_cast<std::uint64_t>(doc.n_tokens));
    out.write(reinterpret_cast<const char*>(doc.centroid.data()),
              static_cast<std::streamsize>(options_.dim * sizeof(float)));
    if (!options_.quantize_sq8) {
      out.write(reinterpret_cast<const char*>(doc.fp32.data()),
                static_cast<std::streamsize>(doc.fp32.size() * sizeof(float)));
    } else {
      out.write(reinterpret_cast<const char*>(doc.scales.data()),
                static_cast<std::streamsize>(doc.scales.size() * sizeof(float)));
      out.write(reinterpret_cast<const char*>(doc.sq8.data()),
                static_cast<std::streamsize>(doc.sq8.size()));
    }
  }
  if (!out) throw std::runtime_error("failed writing multivector index: " + path);
}

MultiVectorIndex MultiVectorIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("could not open multivector index: " + path);
  const std::streamoff end_off = in.tellg();
  if (end_off < 30) throw std::runtime_error("not an epzero multivector index file: " + path);
  const std::uint64_t file_bytes = static_cast<std::uint64_t>(end_off);
  in.seekg(0, std::ios::beg);

  char magic[8]{};
  if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error("not an epzero multivector index file: " + path);
  }
  const auto version = read_pod<std::uint32_t>(in);
  if (version != kVersion) throw std::runtime_error("unsupported multivector index version");
  MultiVectorOptions opts;
  opts.dim = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
  if (opts.dim == 0 || opts.dim > 65536u) throw std::runtime_error("invalid dim in multivector index");
  const auto m_byte = read_pod<std::uint8_t>(in);
  if (m_byte > static_cast<std::uint8_t>(Metric::Cosine)) {
    throw std::runtime_error("invalid metric in multivector index");
  }
  opts.metric = static_cast<Metric>(m_byte);
  opts.quantize_sq8 = read_pod<std::uint8_t>(in) != 0;
  const auto num_docs = read_pod<std::uint64_t>(in);
  const std::uint64_t min_doc_bytes = 16u + static_cast<std::uint64_t>(opts.dim) * sizeof(float);
  if (num_docs > kMaxDocs || num_docs > file_bytes / min_doc_bytes) {
    throw std::runtime_error("multivector index exceeds document limit");
  }

  MultiVectorIndex idx(opts);
  idx.docs_.reserve(static_cast<std::size_t>(num_docs));
  for (std::uint64_t i = 0; i < num_docs; ++i) {
    DocEntry doc;
    doc.label = read_pod<std::uint64_t>(in);
    const auto nt = read_pod<std::uint64_t>(in);
    if (nt == 0 || nt > kMaxTokensPerDoc) throw std::runtime_error("multivector token count corrupt");
    doc.n_tokens = static_cast<std::size_t>(nt);
    doc.centroid.resize(opts.dim);
    if (!in.read(reinterpret_cast<char*>(doc.centroid.data()), static_cast<std::streamsize>(opts.dim * sizeof(float)))) {
      throw std::runtime_error("multivector index truncated");
    }
    if (!opts.quantize_sq8) {
      doc.fp32.resize(doc.n_tokens * opts.dim);
      if (!in.read(reinterpret_cast<char*>(doc.fp32.data()),
                   static_cast<std::streamsize>(doc.fp32.size() * sizeof(float)))) {
        throw std::runtime_error("multivector index truncated");
      }
    } else {
      doc.scales.resize(doc.n_tokens);
      doc.sq8.resize(doc.n_tokens * opts.dim);
      if (!in.read(reinterpret_cast<char*>(doc.scales.data()),
                   static_cast<std::streamsize>(doc.scales.size() * sizeof(float))) ||
          !in.read(reinterpret_cast<char*>(doc.sq8.data()), static_cast<std::streamsize>(doc.sq8.size()))) {
        throw std::runtime_error("multivector index truncated");
      }
    }
    idx.total_tokens_ += doc.n_tokens;
    idx.docs_.emplace(doc.label, std::move(doc));
  }
  idx.rebuild_centroid_index_locked();
  return idx;
}

}  // namespace epzero
