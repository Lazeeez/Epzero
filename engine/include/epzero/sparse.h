#pragma once

// Native sparse vector index with Block-Max WAND pruning for learned sparse representations
// (SPLADE, BGE-M3, BM42) and exact signed sparse inner-product search.
//
// Each vector is a list of (dimension_id, weight) pairs. Search returns the k documents maximizing
// the sparse inner product <q, d>, reported with SearchResult::distance = -dot(q, d) (smaller is
// better, matching TextIndex and HnswIndex so lists compose directly in fuse_rankings()).
//
// Thread safety: add() and remove() may run concurrently with search() and with each other.

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "epzero/hnsw.h"

namespace epzero {

class SparseIndex {
 public:
  static constexpr std::size_t kBlockSize = 128;

  SparseIndex() = default;
  SparseIndex(SparseIndex&& other) noexcept;
  SparseIndex& operator=(SparseIndex&& other) noexcept;

  // Inserts or replaces the sparse vector for `label`. Duplicate dimension ids are summed;
  // zero-weight entries are omitted. Throws on NaN/Inf weights.
  void add(std::uint64_t label, const std::uint32_t* indices, const float* values, std::size_t count);

  // Forgets `label`; returns false if not present.
  bool remove(std::uint64_t label);

  // Returns up to `k` documents with highest inner product (distance = -dot), best first.
  // Uses Block-Max WAND when all query and indexed weights are non-negative, and exact
  // accumulator scoring otherwise.
  std::vector<SearchResult> search(const std::uint32_t* indices, const float* values, std::size_t count,
                                   std::size_t k) const;

  // Same, restricted to documents whose label appears in `allowed_labels[0..allowed_count)`.
  std::vector<SearchResult> search_filtered(const std::uint32_t* indices, const float* values, std::size_t count,
                                            std::size_t k, const std::uint64_t* allowed_labels,
                                            std::size_t allowed_count) const;

  std::size_t size() const;
  bool contains(std::uint64_t label) const;
  std::vector<std::uint64_t> live_labels() const;

  struct StorageStats {
    std::size_t documents = 0;
    std::size_t document_slots = 0;
    std::size_t dimensions = 0;
    std::size_t postings = 0;
    std::size_t blocks = 0;
  };
  StorageStats storage_stats() const;

  // Rebuilds from live documents only, reclaiming tombstones and tightening block upper bounds.
  SparseIndex compacted() const;

  void save(const std::string& path) const;
  static SparseIndex load(const std::string& path);

 private:
  struct Posting {
    std::uint32_t doc;
    float weight;
  };
  struct PostingList {
    std::vector<Posting> postings;   // strictly increasing `doc`
    std::vector<float> block_max;    // max positive weight in each kBlockSize chunk
    std::vector<std::uint32_t> block_last_doc;  // last doc slot in each chunk
    float max_weight = 0.0f;         // max positive weight across the list
    bool has_negative = false;
  };
  struct Doc {
    std::uint64_t label = 0;
    bool live = false;
    std::vector<std::uint32_t> dims;
  };

  void remove_locked(std::uint64_t label);
  void maybe_auto_compact_locked();
  std::vector<SearchResult> search_locked(const std::uint32_t* indices, const float* values, std::size_t count,
                                          std::size_t k, const std::vector<std::uint8_t>* allowed_slots) const;
  SparseIndex compacted_locked() const;

  mutable std::shared_mutex lock_;
  std::unordered_map<std::uint32_t, PostingList> lists_;
  std::vector<Doc> docs_;
  std::unordered_map<std::uint64_t, std::uint32_t> slot_of_;
  std::size_t live_ = 0;
  std::size_t negative_docs_ = 0;
};

}  // namespace epzero
