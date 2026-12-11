#pragma once

// Native multi-vector (ColBERT / ColPali late-interaction MaxSim) index.
//
// Each document stores a variable-length set of token embeddings D = {d_1, ..., d_m} in R^dim
// (either FP32 or per-token symmetric 8-bit quantized for 4x lower RAM). A query Q = {q_1, ..., q_n}
// scores document D by MaxSim:
//
//     MaxSim(Q, D) = sum_{i=1..n} max_{j=1..m} <q_i, d_j>
//
// SearchResult::distance is -MaxSim(Q, D) (smaller is better, composing directly with
// fuse_rankings()). Supports exact MaxSim reranking over candidate labels (`search_filtered`) as
// well as standalone 2-stage search using per-document centroid pre-filtering (`candidate_docs`).
//
// Thread safety: add() and remove() may run concurrently with search() and with each other.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "epzero/distance.h"
#include "epzero/hnsw.h"

namespace epzero {

struct MultiVectorOptions {
  std::size_t dim = 0;
  Metric metric = Metric::Cosine;  // Cosine (normalizes tokens) or InnerProduct (raw dot)
  bool quantize_sq8 = false;       // 4x token storage compression via per-token int8 + scale
};

class MultiVectorIndex {
 public:
  explicit MultiVectorIndex(MultiVectorOptions options);
  MultiVectorIndex(MultiVectorIndex&& other) noexcept;
  MultiVectorIndex& operator=(MultiVectorIndex&& other) noexcept;

  // Inserts or replaces the `n_tokens` token embeddings (n_tokens * dim floats) for `label`.
  void add(std::uint64_t label, const float* tokens, std::size_t n_tokens);
  bool remove(std::uint64_t label);

  // Exact MaxSim score for one document (returns 0 if label not found).
  float score(std::uint64_t label, const float* query_tokens, std::size_t n_query_tokens) const;

  // Searches all live documents. When `candidate_docs > 0` and `candidate_docs < size()`, first
  // selects the top `candidate_docs` documents by centroid similarity and runs exact MaxSim on them.
  std::vector<SearchResult> search(const float* query_tokens, std::size_t n_query_tokens, std::size_t k,
                                   std::size_t candidate_docs = 0) const;

  // Exact MaxSim over `allowed_labels[0..allowed_count)` — ideal for ColBERT 2nd-stage reranking.
  std::vector<SearchResult> search_filtered(const float* query_tokens, std::size_t n_query_tokens, std::size_t k,
                                            const std::uint64_t* allowed_labels, std::size_t allowed_count) const;

  std::size_t dim() const noexcept { return options_.dim; }
  Metric metric() const noexcept { return options_.metric; }
  bool quantize_sq8() const noexcept { return options_.quantize_sq8; }
  std::size_t size() const;
  std::size_t total_tokens() const;
  bool contains(std::uint64_t label) const;
  std::vector<std::uint64_t> live_labels() const;
  bool has_centroid_index() const;

  // Returns a fresh compacted copy (reclaiming hash table slack and centroid HNSW tombstones).
  MultiVectorIndex compacted() const;

  void save(const std::string& path) const;
  static MultiVectorIndex load(const std::string& path);

 private:
  static constexpr std::size_t kCentroidHnswThreshold = 128;

  struct DocEntry {
    std::uint64_t label = 0;
    std::size_t n_tokens = 0;
    std::vector<float> fp32;       // populated when !quantize_sq8
    std::vector<std::uint8_t> sq8; // populated when quantize_sq8 (code = round(x / scale) + 128)
    std::vector<float> scales;     // per-token scale when quantize_sq8
    std::vector<float> centroid;   // mean token vector (unit-normalized if Cosine) for stage-1 pruning
  };

  void rebuild_centroid_index_locked();
  void upsert_centroid_locked(std::uint64_t label, const float* centroid);
  float maxsim_doc_locked(const DocEntry& doc, const float* q_tokens, std::size_t n_q,
                          const std::int8_t* q_int8, const float* q_scales, const float* q_sums) const noexcept;
  void prepare_queries(const float* query_tokens, std::size_t n_q, std::vector<float>& q_norm,
                       std::vector<std::int8_t>& q_int8, std::vector<float>& q_scales,
                       std::vector<float>& q_sums) const;

  MultiVectorOptions options_;
  DistanceFn ip_fn_ = nullptr;
  DistanceX4Fn ip_x4_fn_ = nullptr;
  Sq8IntDotFn sq8_dot_ = nullptr;
  Sq8IntDotX4Fn sq8_dot_x4_ = nullptr;
  mutable std::shared_mutex lock_;
  std::unordered_map<std::uint64_t, DocEntry> docs_;
  std::unique_ptr<HnswIndex> centroid_index_;
  std::size_t total_tokens_ = 0;
};

}  // namespace epzero
